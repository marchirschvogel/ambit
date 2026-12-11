#!/usr/bin/env python3

# Copyright (c) 2019-2026, Dr.-Ing. Marc Hirschvogel
# All rights reserved.

# This source code is licensed under the MIT-style license found in the
# LICENSE file in the root directory of this source tree.

import time, copy
import numpy as np
from dolfinx import fem
import dolfinx.fem.petsc
import ufl
from petsc4py import PETSc

from ..solver import solver_nonlin
from .. import ioparams
from .. import utilities, meshutils
from ..mpiroutines import allgather_vec

from .fluid_ale_main import FluidmechanicsAleProblem
from .fluid_multiphase_main import FluidmechanicsMultiphaseProblem
from ..fluid.fluid_main import FluidmechanicsSolverPrestr
from ..base import problem_base, solver_base


class FluidmechanicsAleMultiphaseProblem(problem_base):
    def __init__(
        self,
        pbase,
        io_params,
        time_params_fluid,
        time_params_phasefield,
        fem_params_fluid,
        fem_params_phasefield,
        fem_params_ale,
        constitutive_models_fluid,
        constitutive_models_phasefield,
        constitutive_models_ale,
        bc_dict_fluid,
        bc_dict_phasefield,
        bc_dict_ale,
        time_curves,
        io,
        coupling_params={},
        mor_params={},
        pbfa=None,
    ):
        self.pbase = pbase

        # pointer to communicator
        self.comm = self.pbase.comm

        ioparams.check_params_coupling_fsi_fluid_ale(coupling_params[0])

        self.problem_physics = "fluid_ale_multiphase"

        # instantiate problem classes
        # fluid-ALE
        if pbfa is None:
            self.pbfa = FluidmechanicsAleProblem(
                pbase,
                io_params,
                time_params_fluid,
                fem_params_fluid,
                fem_params_ale,
                constitutive_models_fluid,
                constitutive_models_ale,
                bc_dict_fluid,
                bc_dict_ale,
                time_curves,
                io,
                coupling_params=coupling_params[0],
                mor_params=mor_params,
                is_multiphase=True,
            )
        else:
            self.pbfa = pbfa

        # fluid-phasefield
        self.pbfp = FluidmechanicsMultiphaseProblem(
            pbase,
            io_params,
            time_params_fluid,
            time_params_phasefield,
            fem_params_fluid,
            fem_params_phasefield,
            constitutive_models_fluid,
            constitutive_models_phasefield,
            bc_dict_fluid,
            bc_dict_phasefield,
            time_curves,
            io,
            coupling_params=coupling_params[1],
            mor_params=mor_params,
            is_ale=True,
            pbf=self.pbfa.pbf
        )

        self.pbf = self.pbfa.pbf
        self.pba = self.pbfa.pba
        self.pbp = self.pbfp.pbp

        # set ALE variables for phase field
        self.pbp.alevar["Fale"] = self.pba.ki.F(self.pba.d)
        self.pbp.alevar["Fale_old"] = self.pba.ki.F(self.pba.d_old)
        self.pbp.alevar["Fale_veryold"] = self.pba.ki.F(self.pba.d_veryold)
        self.pbp.alevar["w"] = self.pba.wel
        self.pbp.alevar["w_old"] = self.pba.w_old

        self.pbrom = self.pbf  # ROM problem can only be fluid
        self.pbrom_host = self

        self.sub_solve = False
        self.print_subiter = False
        self.have_condensed_variables = False

        self.io = io

        self.set_coupling_parameters()

        self.numdof = self.pbfa.numdof + self.pbp.numdof

        self.localsolve = False

        # number of fields involved
        self.nfields = 5

        # store some info on variable and equation names (used e.g. in solver print)
        self.var_names = self.pbf.var_names + self.pbp.var_names + self.pba.var_names
        self.eq_names = self.pbf.eq_names + self.pbp.eq_names + self.pba.eq_names

        # residual and matrix lists
        self.r_list, self.r_list_rom = (
            [None] * self.nfields,
            [None] * self.nfields,
        )
        self.K_list, self.K_list_rom = (
            [[None] * self.nfields for _ in range(self.nfields)],
            [[None] * self.nfields for _ in range(self.nfields)],
        )

    def set_coupling_parameters(self):
        pass

    def get_problem_var_list(self):
        vlist_, is_ghosted = self.pbf.get_problem_var_list()
        vlist_p, is_ghosted_p = self.pbp.get_problem_var_list()
        vlist_ += vlist_p
        is_ghosted += is_ghosted_p
        vlist_a, is_ghosted_a = self.pba.get_problem_var_list()
        vlist_ += vlist_a
        is_ghosted += is_ghosted_a
        return vlist_, is_ghosted

    def set_variational_forms(self):
        self.set_variational_forms_residual()
        self.set_variational_forms_jacobian()

    def set_variational_forms_residual(self):
        # fluid, ALE, fluid-ALE coupling
        self.pbfa.set_variational_forms_residual()
        # need to set these here - after fluid has done its job and phasefield is about to come...
        self.pbp.fluidvar["alpha"], self.pbp.fluidvar["alpha_old"], self.pbp.fluidvar["alpha_mid"] = [None], [None], [None]
        for n, M in enumerate(self.pbf.domain_ids):
            self.pbp.fluidvar["alpha"][n] = self.pbf.alpha[n]
            self.pbp.fluidvar["alpha_old"][n] = self.pbf.alpha_old[n]
            self.pbp.fluidvar["alpha_mid"][n] = self.pbf.alpha_mid[n]
        # phasefield
        self.pbp.set_variational_forms_residual()
        # fluid-phasefield coupling
        self.pbfp.set_variational_forms_residual_coupling()
        # ALE-phasefield coupling
        self.set_variational_forms_residual_coupling()

    def set_variational_forms_jacobian(self):
        # fluid, ALE, fluid-ALE coupling
        self.pbfa.set_variational_forms_jacobian()
        # phasefield
        self.pbp.set_variational_forms_jacobian()
        # fluid-phasefield coupling
        self.pbfp.set_variational_forms_jacobian_coupling()
        # ALE-phasefield coupling
        self.set_variational_forms_jacobian_coupling()

    def set_variational_forms_residual_coupling(self):
        pass

    def set_variational_forms_jacobian_coupling(self):
        # derivative of phasefield and potential w.r.t. ALE displacement
        self.weakform_lin_phid = ufl.derivative(self.pbp.weakform_phi, self.pba.d, self.pba.dd)
        self.weakform_lin_mud = ufl.derivative(self.pbp.weakform_mu, self.pba.d, self.pba.dd)

    def set_problem_residual_jacobian_forms(self, pre=False):
        # fluid, ALE, fluid-ALE coupling
        self.pbfa.set_problem_residual_jacobian_forms(pre=pre)
        # phasefield
        self.pbp.set_problem_residual_jacobian_forms()
        # fluid-phasefield coupling
        self.pbfp.set_problem_residual_jacobian_forms_coupling()
        # ALE-phasefield coupling
        self.set_problem_residual_jacobian_forms_coupling()

    def set_problem_residual_jacobian_forms_coupling(self):
        ts = time.time()
        utilities.print_status(
            "FEM form compilation for phasefield-ALE coupling...",
            self.comm,
            e=" ",
        )
        self.jac_phid = fem.form(self.weakform_lin_phid, entity_maps=self.io.entity_maps)
        self.jac_mud = fem.form(self.weakform_lin_mud, entity_maps=self.io.entity_maps)

        te = time.time() - ts
        utilities.print_status("t = %.4f s" % (te), self.comm)

    def set_problem_vector_matrix_structures(self):
        # fluid, ALE, fluid-ALE coupling
        self.pbfa.set_problem_vector_matrix_structures()
        # phasefield
        self.pbp.set_problem_vector_matrix_structures()
        # fluid-phasefield coupling
        self.pbfp.set_problem_vector_matrix_structures_coupling()
        # ALE-phasefield coupling
        self.set_problem_vector_matrix_structures_coupling()

    def set_problem_vector_matrix_structures_coupling(self):
        ts = time.time()
        utilities.print_status("Creating vector and matrix data structures for phasefield-ALE coupling...", self.pbase.comm, e=" ")

        self.K_phid = fem.petsc.assemble_matrix(self.jac_phid, self.pbp.dbcs)
        self.K_phid.assemble()
        self.K_mud = fem.petsc.assemble_matrix(self.jac_mud, [])
        self.K_mud.assemble()

        te = time.time() - ts
        utilities.print_status("t = %.4f s" % (te), self.comm)

    def assemble_residual(self, t, subsolver=None):
        self.pbfa.assemble_residual(t)
        self.pbp.assemble_residual(t)
        self.pbfp.assemble_residual_coupling(t)

        self.r_list[0] = self.pbf.r_list[0]
        self.r_list[1] = self.pbf.r_list[1]
        self.r_list[2] = self.pbp.r_list[0]
        self.r_list[3] = self.pbp.r_list[1]
        self.r_list[4] = self.pba.r_list[0]

    def assemble_residual_coupling(self, t, subsolver=None):
        pass # no additional residual coupling contributions

    def assemble_stiffness(self, t, subsolver=None):
        self.pbfa.assemble_stiffness(t)
        self.pbp.assemble_stiffness(t)
        self.pbfp.assemble_stiffness_coupling(t)
        # phase field w.r.t. ALE
        self.assemble_stiffness_coupling(t)

        # fluid momentum
        self.K_list[0][0] = self.pbf.K_list[0][0]   # w.r.t. velocity
        self.K_list[0][1] = self.pbf.K_list[0][1]   # w.r.t. pressure
        self.K_list[0][2] = self.pbfp.K_vphi        # w.r.t. phase
        self.K_list[0][3] = self.pbfp.K_vmu         # w.r.t. potential
        self.K_list[0][4] = self.pbfa.K_list[0][2]  # w.r.t. ALE displacement
        # fluid continuity
        self.K_list[1][0] = self.pbf.K_list[1][0]   # w.r.t. velocity
        self.K_list[1][1] = self.pbf.K_list[1][1]   # w.r.t. pressure
        self.K_list[1][2] = self.pbfp.K_pphi        # w.r.t. phase
        self.K_list[1][4] = self.pbfa.K_list[1][2]  # w.r.t. ALE displacement

        # phase field
        self.K_list[2][0] = self.pbfp.K_phiv       # w.r.t. velocity
        self.K_list[2][1] = self.pbfp.K_phip       # w.r.t. pressure
        self.K_list[2][2] = self.pbp.K_list[0][0]  # w.r.t. phase
        self.K_list[2][3] = self.pbp.K_list[0][1]  # w.r.t. potential
        self.K_list[2][4] = self.K_phid            # w.r.t. ALE displacement
        # potential
        self.K_list[3][2] = self.pbp.K_list[1][0]  # w.r.t. phase
        self.K_list[3][3] = self.pbp.K_list[1][1]  # w.r.t. potential
        self.K_list[3][4] = self.K_mud             # w.r.t. ALE displacement

        # ALE
        self.K_list[4][0] = self.pbfa.K_list[2][0]  # w.r.t. velocity
        self.K_list[4][4] = self.pba.K_list[0][0]   # w.r.t. ALE displacement

    def assemble_stiffness_coupling(self, t):
        # derivative of phase field w.r.t. ALE displacement
        self.K_phid.zeroEntries()
        fem.petsc.assemble_matrix(self.K_phid, self.jac_phid, self.pbp.dbcs)
        self.K_phid.assemble()

        # derivative of potential w.r.t. ALE displacement
        self.K_mud.zeroEntries()
        fem.petsc.assemble_matrix(self.K_mud, self.jac_mud, [])
        self.K_mud.assemble()

    def get_solver_index_sets(self, isoptions={}, blocked=False):
        if self.rom is not None:  # currently, ROM can only be on (subset of) first variable
            vvec_or0 = self.rom.V.getOwnershipRangeColumn()[0]
            vvec_ls = self.rom.V.getLocalSize()[1]
        else:
            vvec_or0 = self.pbf.v.x.petsc_vec.getOwnershipRange()[0]
            vvec_ls = self.pbf.v.x.petsc_vec.getLocalSize()

        if blocked:
            offset_v = vvec_or0 + self.pbf.p.x.petsc_vec.getOwnershipRange()[0]
        else:
            offset_v = vvec_or0 + self.pbf.p.x.petsc_vec.getOwnershipRange()[0] + self.pbp.phi.x.petsc_vec.getOwnershipRange()[0] + self.pbp.mu.x.petsc_vec.getOwnershipRange()[0]
        iset_v = PETSc.IS().createStride(vvec_ls, first=offset_v, step=1, comm=self.comm)
        iset_v.setBlockSize(self.pbf.v.x.petsc_vec.getBlockSize())

        offset_p = offset_v + vvec_ls
        iset_p = PETSc.IS().createStride(
            self.pbf.p.x.petsc_vec.getLocalSize(),
            first=offset_p,
            step=1,
            comm=self.comm,
        )
        iset_p.setBlockSize(self.pbf.p.x.petsc_vec.getBlockSize())

        if blocked:
            offset_phi = self.pbp.phi.x.petsc_vec.getOwnershipRange()[0]
        else:
            offset_phi = offset_p + self.pbf.p.x.petsc_vec.getLocalSize()
        iset_phi = PETSc.IS().createStride(
            self.pbp.phi.x.petsc_vec.getLocalSize(),
            first=offset_phi,
            step=1,
            comm=self.comm,
        )
        iset_phi.setBlockSize(self.pbp.phi.x.petsc_vec.getBlockSize())

        offset_mu = offset_phi + self.pbp.phi.x.petsc_vec.getLocalSize()
        iset_mu = PETSc.IS().createStride(
            self.pbp.mu.x.petsc_vec.getLocalSize(),
            first=offset_mu,
            step=1,
            comm=self.comm,
        )
        iset_mu.setBlockSize(self.pbp.mu.x.petsc_vec.getBlockSize())

        if blocked:
            offset_d = self.pba.d.x.petsc_vec.getOwnershipRange()[0]
        else:
            offset_d = offset_mu + self.pbp.mu.x.petsc_vec.getLocalSize()
        iset_d = PETSc.IS().createStride(
            self.pba.d.x.petsc_vec.getLocalSize(),
            first=offset_d,
            step=1,
            comm=self.comm,
        )
        iset_d.setBlockSize(self.pba.d.x.petsc_vec.getBlockSize())

        ilist = [iset_v, iset_p, iset_phi, iset_mu, iset_d]

        return ilist


    ### now the base routines for this problem

    def read_restart(self, sname, N):
        self.pbfa.read_restart(sname, N)
        self.pbp.read_restart(sname, N)

    def evaluate_initial(self):
        self.pbfa.evaluate_initial()
        self.pbp.evaluate_initial()

    def write_output_ini(self):
        self.pbfa.write_output_ini()
        self.pbp.write_output_ini()

    def write_output_pre(self):
        self.pbfa.write_output_pre()
        self.pbp.write_output_pre()

    def evaluate_pre_solve(self, t, N, dt, om=1.0):
        self.pbfa.evaluate_pre_solve(t, N, dt, om=om)
        self.pbp.evaluate_pre_solve(t, N, dt, om=om)

    def evaluate_post_solve(self, t, N):
        self.pbfa.evaluate_post_solve(t, N)
        self.pbp.evaluate_post_solve(t, N)
        self.pbfp.evaluate_post_solve_coupling(t, N)

    def set_output_state(self, N):
        self.pbfa.set_output_state(N)
        self.pbp.set_output_state(N)

    def write_output(self, N, t, msh=False):
        self.pbfa.write_output(N=N, t=t)
        self.pbp.write_output(N=N, t=t)

    def update(self):
        # update time step - fluid+flow0d and ALE
        self.pbfa.update()
        self.pbp.update()

    def print_to_screen(self):
        self.pbfa.print_to_screen()
        self.pbp.print_to_screen()

    def induce_state_change(self):
        self.pbfa.induce_state_change()
        self.pbp.induce_state_change()

    def write_restart(self, sname, N, force=False):
        self.pbfa.write_restart(sname, N, force=force)
        self.pbp.write_restart(sname, N, force=force)

    def check_abort(self, t):
        return False

    def destroy(self):
        self.pbfa.destroy()
        self.pbp.destroy()


class FluidmechanicsAleMultiphaseSolver(solver_base):
    def initialize_nonlinear_solver(self):
        self.pb.set_problem_residual_jacobian_forms(pre=self.pb.pbf.pre)
        self.pb.set_problem_vector_matrix_structures()

        self.evaluate_assemble_system_initial()

        # initialize nonlinear solver class
        self.solnln = solver_nonlin.solver_nonlinear([self.pb], self.solver_params)

        if self.pb.pbf.prestress_initial or self.pb.pbf.prestress_initial_only:
            solver_params_prestr = copy.deepcopy(self.solver_params)
            # modify solver parameters in case user specified alternating ones for prestressing (should do, because it's a 2x2 problem)
            try:
                solver_params_prestr["solve_type"] = self.solver_params["solve_type_prestr"]
            except:
                pass
            try:
                solver_params_prestr["block_precond"] = self.solver_params["block_precond_prestr"]
            except:
                pass
            try:
                solver_params_prestr["precond_fields"] = self.solver_params["precond_fields_prestr"]
            except:
                pass
            # initialize fluid mechanics solver
            self.solverprestr = FluidmechanicsSolverPrestr(self.pb.pbf, solver_params_prestr)

    def solve_initial_state(self):
        # in case we want to prestress with MULF (Gee et al. 2010) prior to solving the 3D-0D problem
        if self.pb.pbf.pre:
            # solve reduced-solid/FrSI prestress problem
            self.solverprestr.solve_initial_prestress()

        # consider consistent initial acceleration
        if (
            self.pb.pbf.fluid_governing_type == "navierstokes_transient"
            or self.pb.pbf.fluid_governing_type == "stokes_transient"
        ) and self.pb.pbase.restart_step == 0:
            ts = time.time()
            utilities.print_status(
                "Setting forms and solving for consistent initial acceleration...",
                self.pb.comm,
                e=" ",
            )

            # weak form at initial state for consistent initial acceleration solve
            weakform_a = (
                self.pb.pbf.deltaW_kin_old
                + self.pb.pbf.deltaW_int_old
                - self.pb.pbf.deltaW_ext_old
            )
            res_a = fem.form(weakform_a, entity_maps=self.pb.pbf.io.entity_maps)

            # solve for consistent initial acceleration a_old
            if self.pb.pbf.ti.discretely_conservative:
                weakform_lin_aa = ufl.as_ufl(0)
                for n in range(self.pb.pbf.num_domains):
                    weakform_lin_aa += ufl.derivative(weakform_a, self.pb.pbf.amom_old[n], self.pb.pbf.dv)  # actually linear in amom_old

                jac_aa = fem.form(weakform_lin_aa, entity_maps=self.pb.pbf.io.entity_maps)
                for n in range(self.pb.pbf.num_domains):
                    self.solnln.solve_consistent_init(res_a, jac_aa, self.pb.pbf.amom_old[n])
            else:
                weakform_lin_aa = ufl.derivative(weakform_a, self.pb.pbf.a_old, self.pb.pbf.dv)  # actually linear in a_old
                jac_aa = fem.form(weakform_lin_aa, entity_maps=self.pb.pbf.io.entity_maps)
                self.solnln.solve_consistent_init(res_a, jac_aa, self.pb.pbf.a_old)

            te = time.time() - ts
            utilities.print_status("t = %.4f s" % (te), self.pb.comm)

    def solve_nonlinear_problem(self, t, N):
        self.solnln.newton(t, N)

    def print_timestep_info(self, N, t, dt, Nmax, ni, li, wt):
        # print time step info to screen
        self.pb.pbf.ti.print_timestep(N, t, dt, Nmax, self.solnln.lsp, ni=ni, li=li, wt=wt)
