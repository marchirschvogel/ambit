#!/usr/bin/env python3

# Copyright (c) 2019-2026, Dr.-Ing. Marc Hirschvogel
# All rights reserved.

# This source code is licensed under the MIT-style license found in the
# LICENSE file in the root directory of this source tree.

import time
import copy
import numpy as np
from dolfinx import fem
import dolfinx.fem.petsc
import ufl
from petsc4py import PETSc

from ..solver import solver_nonlin
from .. import utilities, ioparams, meshutils

from ..fluid.fluid_main import (
    FluidmechanicsProblem,
    FluidmechanicsSolverPrestr,
)
from ..phasefield.phasefield_main import PhasefieldProblem
from ..base import problem_base, solver_base


class FluidmechanicsMultiphaseProblem(problem_base):
    def __init__(
        self,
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
        coupling_params={},
        mor_params={},
        pbf=None,
        pbp=None,
        is_ale=False,
    ):
        self.pbase = pbase
        self.pbf = pbf
        self.pbp = pbp

        # pointer to communicator
        self.comm = self.pbase.comm

        ioparams.check_params_coupling_fluid_multiphase(coupling_params)

        self.problem_physics = "fluid_multiphase"

        # instantiate problem classes
        # fluid
        if pbf is None:
            self.pbf = FluidmechanicsProblem(
                pbase,
                io_params,
                time_params_fluid,
                fem_params_fluid,
                constitutive_models_fluid,
                bc_dict_fluid,
                time_curves,
                io,
                mor_params=mor_params,
                is_ale=is_ale,
                is_multiphase=True,
            )
        # phase field
        if pbp is None:
            self.pbp = PhasefieldProblem(
                pbase,
                io_params,
                time_params_phasefield,
                fem_params_phasefield,
                constitutive_models_phasefield,
                bc_dict_phasefield,
                time_curves,
                io,
                mor_params=mor_params,
                is_ale=is_ale,
                is_advected=True,
            )
        self.coupling_params = coupling_params
        self.set_coupling_parameters()

        self.pbf.phasevar["phi"] = self.pbp.phi
        self.pbf.phasevar["phi_old"] = self.pbp.phi_old
        self.pbf.phasevar["phi_veryold"] = self.pbp.phi_veryold
        self.pbf.phasevar["mu"] = self.pbp.mu
        self.pbf.phasevar["mu_old"] = self.pbp.mu_old
        self.pbf.phasevar["phidot"] = self.pbp.phidot
        self.pbf.phasevar["phidot_old"] = self.pbp.phidot_old
        self.pbf.phasevar["phi_range"] = self.pbp.phi_range
        self.pbf.phasevar["clip_phi_param_eval"] = self.clip_phi_param_eval
        self.pbf.phasevar["epsilon_clip"] = self.epsilon_clip
        self.pbf.phasevar["smooth_clip"] = self.smooth_clip
        # pass phasefield constitutive class to be available in fluid - not made use of so far ...
        self.pbf.phasevar["ma"] = self.pbp.ma

        self.pbp.fluidvar["v"] = self.pbf.v
        self.pbp.fluidvar["v_old"] = self.pbf.v_old
        self.pbp.fluidvar["p"] = self.pbf.p
        self.pbp.fluidvar["p_old"] = self.pbf.p_old

        self.pbrom = self.pbf  # ROM problem can only be fluid
        self.pbrom_host = self

        self.io = io

        # indicator for no periodic reference state estimation
        self.noperiodicref = 1

        self.localsolve = False
        self.sub_solve = False
        self.print_subiter = False
        self.have_condensed_variables = False

        self.numdof = self.pbf.numdof + self.pbp.numdof

        # number of fields involved
        self.nfields = 4

        # store some info on variable and equation names (used e.g. in solver print)
        self.var_names = self.pbf.var_names + self.pbp.var_names
        self.eq_names = self.pbf.eq_names + self.pbp.eq_names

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
        self.capillary_force_from_korteweg_stress = self.coupling_params.get("capillary_force_from_korteweg_stress", False)
        self.clip_phi_param_eval = self.coupling_params.get("clip_phi_param_eval", {"density_mom": False, "density_cont": False, "density_grav": False, "viscosity": False})
        self.epsilon_clip = self.coupling_params.get("epsilon_clip", 1e-3)
        self.smooth_clip = self.coupling_params.get("smooth_clip", None)

    def get_problem_var_list(self):
        vlist_, is_ghosted = self.pbf.get_problem_var_list()
        vlist_p, is_ghosted_p = self.pbp.get_problem_var_list()
        vlist_ += vlist_p
        is_ghosted += is_ghosted_p
        return vlist_, is_ghosted

    # defines the monolithic coupling forms for fluid mechanics with multiple phases
    def set_variational_forms(self):
        self.set_variational_forms_residual()
        self.set_variational_forms_jacobian()

    def set_variational_forms_residual(self):
        self.pbf.set_variational_forms_residual()
        # need to set these here - after fluid has done its job and phasefield is about to come...
        self.pbp.fluidvar["alpha"], self.pbp.fluidvar["alpha_old"], self.pbp.fluidvar["alpha_mid"] = [None]*self.pbf.num_domains, [None]*self.pbf.num_domains, [None]*self.pbf.num_domains
        for n, M in enumerate(self.pbf.domain_ids):
            self.pbp.fluidvar["alpha"][n] = self.pbf.alpha[n]
            self.pbp.fluidvar["alpha_old"][n] = self.pbf.alpha_old[n]
            self.pbp.fluidvar["alpha_mid"][n] = self.pbf.alpha_mid[n]
        self.pbp.set_variational_forms_residual()
        self.set_variational_forms_residual_coupling()

    def set_variational_forms_jacobian(self):
        self.pbf.set_variational_forms_jacobian()
        self.pbp.set_variational_forms_jacobian()
        self.set_variational_forms_jacobian_coupling()

    def set_variational_forms_residual_coupling(self):
        # add capillary force to fluid momentum
        self.capillary_force, self.capillary_force_old, self.capillary_force_mid = ufl.as_ufl(0), ufl.as_ufl(0), ufl.as_ufl(0)

        for n, M in enumerate(self.pbf.domain_ids):
            if self.capillary_force_from_korteweg_stress:
                self.capillary_force -= self.pbf.vf.korteweg_stress(self.pbp.phi, self.pbp.mu, self.pbp.ma[n].driv_force(self.pbp.phi, returnquantity="pot"), self.pbp.kappa[n], self.pbf.dx(M), F=self.pbf.alevar["Fale"])
                self.capillary_force_old -= self.pbf.vf.korteweg_stress(self.pbp.phi_old, self.pbp.mu_old, self.pbp.ma[n].driv_force(self.pbp.phi_old, returnquantity="pot"), self.pbp.kappa[n], self.pbf.dx(M), F=self.pbf.alevar["Fale_old"])
                self.capillary_force_mid -= self.pbf.vf.korteweg_stress(self.pbf.phasevar["phi_mid"], self.pbf.phasevar["mu_mid"], self.pbp.ma[n].driv_force(self.pbf.phasevar["phi_mid"], returnquantity="pot"), self.pbp.kappa[n], self.pbf.dx(M), F=self.pbf.alevar["Fale_mid"])
            else:
                self.capillary_force += self.pbf.vf.capillary_force(self.pbp.phi, self.pbp.mu, self.pbf.dx(M), F=self.pbf.alevar["Fale"])
                self.capillary_force_old += self.pbf.vf.capillary_force(self.pbp.phi_old, self.pbp.mu_old, self.pbf.dx(M), F=self.pbf.alevar["Fale_old"])
                self.capillary_force_mid += self.pbf.vf.capillary_force(self.pbf.phasevar["phi_mid"], self.pbf.phasevar["mu_mid"], self.pbf.dx(M), F=self.pbf.alevar["Fale_mid"])

        # in case fluid uses stabilization, collect additional LSIC terms (capillary force contributions handled already inside fluid...)
        if self.pbf.stabilization is not None:
            self.weakform_stab_rbvms_vprime_coup, self.weakform_stab_rbvms_vprime_coup_old = ufl.as_ufl(0), ufl.as_ufl(0)
            self.weakform_stab_rbvms_pprime_coup, self.weakform_stab_rbvms_pprime_coup_old = ufl.as_ufl(0), ufl.as_ufl(0)
            # first do case of reduced mass residual, which needs an extra LSIC term
            if self.pbf.continuity_formulation=="reduced" and (self.pbf.scheme_type["res_p"] == "full" or self.pbf.scheme_type["res_p"] == "full_bulk"):
                self.deltaW_int_stabredch, self.deltaW_int_stabredch_old, self.deltaW_int_stabredch_mid = ufl.as_ufl(0), ufl.as_ufl(0), ufl.as_ufl(0)
                self.weakform_stab_rbvms_pprime_reduced, self.weakform_stab_rbvms_pprime_reduced_old, self.weakform_stab_rbvms_pprime_reduced_mid = [], [], []
                for n, M in enumerate(self.pbf.domain_ids):
                    if self.pbf.num_dupl == 1:
                        j = 0
                    else:
                        j = n
                    if self.pbf.scheme_type["res_p"] == "full":
                        res_p_ch = self.pbf.vf.res_p_strong_reduced_ch(self.pbf.alpha[n], self.pbp.ma[n].diffusive_flux(self.pbp.mu, self.pbp.phi, p=self.pbf.p_[j], F=self.pbf.alevar["Fale"], alpha=self.pbf.alpha[n]), F=self.pbf.alevar["Fale"])
                        res_p_ch_old = self.pbf.vf.res_p_strong_reduced_ch(self.pbf.alpha_old[n], self.pbp.ma[n].diffusive_flux(self.pbp.mu_old, self.pbp.phi_old, p=self.pbf.p_old_[j], F=self.pbf.alevar["Fale_old"], alpha=self.pbf.alpha_old[n]), F=self.pbf.alevar["Fale_old"])
                        res_p_ch_mid = self.pbf.vf.res_p_strong_reduced_ch(self.pbf.alpha_mid[n], self.pbp.ma[n].diffusive_flux(self.pbf.phasevar["mu_mid"], self.pbf.phasevar["phi_mid"], p=self.pbf.pf_mid_[j], F=self.pbf.alevar["Fale_mid"], alpha=self.pbf.alpha_mid[n]), F=self.pbf.alevar["Fale_mid"])
                    else:
                        res_p_ch = ufl.as_ufl(0)
                        res_p_ch_old = ufl.as_ufl(0)
                        res_p_ch_mid = ufl.as_ufl(0)
                    rho = self.pbf.vf.get_density(self.pbf.rho[n], chi=self.pbf.chi_c)
                    rho_old = self.pbf.vf.get_density(self.pbf.rho[n], chi=self.pbf.chi_c_old)
                    rho_mid = self.pbf.vf.get_density(self.pbf.rho[n], chi=self.pbf.chi_c_mid)
                    drho = ufl.diff(rho, self.pbp.phi)
                    drho_old = ufl.diff(rho_old, self.pbp.phi_old)
                    drho_mid = ufl.diff(rho_mid, self.pbf.phasevar["phi_mid"])

                    rho_bar = sum(self.pbf.rho[n]) / len(self.pbf.rho[n])

                    Jphidot_mid_fluid = self.pbf.timefac_m * self.pbp.Jphidot + (1.0 - self.pbf.timefac_m) * self.pbp.Jphidot_old  # NOTE: Need fluid midpoint here!
                    res_phi_strong = self.pbp.vf.res_phi_strong(self.pbp.Jphidot, self.pbp.phi, self.pbp.ma[n].diffusive_flux(self.pbp.mu, self.pbp.phi, p=self.pbf.p_[j], F=self.pbf.alevar["Fale"], alpha=self.pbf.alpha[n]), v=self.pbf.v, w=self.pbf.alevar["w"], F=self.pbf.alevar["Fale"])
                    res_phi_strong_old = self.pbp.vf.res_phi_strong(self.pbp.Jphidot_old, self.pbp.phi_old, self.pbp.ma[n].diffusive_flux(self.pbp.mu_old, self.pbp.phi_old, p=self.pbf.p_old_[j], F=self.pbf.alevar["Fale_old"], alpha=self.pbf.alpha_old[n]), v=self.pbf.v_old, w=self.pbf.alevar["w_old"], F=self.pbf.alevar["Fale_old"])
                    res_phi_strong_mid = self.pbp.vf.res_phi_strong(Jphidot_mid_fluid, self.pbp.phi_mid, self.pbp.ma[n].diffusive_flux(self.pbf.phasevar["mu_mid"], self.pbf.phasevar["phi_mid"], p=self.pbf.pf_mid_[j], F=self.pbf.alevar["Fale_mid"], alpha=self.pbf.alpha_mid[n]), v=self.pbf.vel_mid, w=self.pbf.alevar["w_mid"], F=self.pbf.alevar["Fale_mid"])

                    self.deltaW_int_stabredch += self.pbf.vf.stab_lsic(
                        self.pbf.scale_lsic,
                        self.pbf.var_v,
                        res_p_ch + (drho/rho_bar) * res_phi_strong,  # reconstructed full mass residual
                        self.pbf.tau_c[n],
                        self.pbf.rho[n],
                        self.pbf.dx(M),
                        F=self.pbf.alevar["Fale"],
                    )
                    self.deltaW_int_stabredch_old += self.pbf.vf.stab_lsic(
                        self.pbf.scale_lsic,
                        self.pbf.var_v,
                        res_p_ch_old + (drho_old/rho_bar) * res_phi_strong_old,  # reconstructed full mass residual
                        self.pbf.tau_c_old[n],
                        self.pbf.rho[n],
                        self.pbf.dx(M),
                        F=self.pbf.alevar["Fale_old"],
                    )
                    self.deltaW_int_stabredch_mid += self.pbf.vf.stab_lsic(
                        self.pbf.scale_lsic,
                        self.pbf.var_v,
                        res_p_ch_mid + (drho_mid/rho_bar) * res_phi_strong_mid,  # reconstructed full mass residual
                        self.pbf.tau_c_mid[n],
                        self.pbf.rho[n],
                        self.pbf.dx(M),
                        F=self.pbf.alevar["Fale_mid"],
                    )

                    if self.pbf.full_rbvms_coupled:
                        # additional LSIC term to reduced / Brunk continuity
                        res_mass = self.pbf.residual_p_strong[n] + res_p_ch + (drho/rho_bar) * res_phi_strong
                        res_mass_old = self.pbf.residual_p_strong_old[n] + res_p_ch_old + (drho_old/rho_bar) * res_phi_strong_old
                        res_mass_mid = self.pbf.residual_p_strong_mid[n] + res_p_ch_mid + (drho_mid/rho_bar) * res_phi_strong_mid
                        df = list(self.pbp.constitutive_models["MAT" + str(n + 1)]["diffusive_flux"].keys())[0]
                        mob = self.pbp.ma[n].mobility(self.pbp.phi, self.pbp.constitutive_models["MAT" + str(n + 1)]["diffusive_flux"][df])
                        mob_old = self.pbp.ma[n].mobility(self.pbp.phi_old, self.pbp.constitutive_models["MAT" + str(n + 1)]["diffusive_flux"][df])
                        mob_mid = self.pbp.ma[n].mobility(self.pbp.phi_mid, self.pbp.constitutive_models["MAT" + str(n + 1)]["diffusive_flux"][df])
                        self.weakform_stab_rbvms_pprime_reduced.append(
                            self.pbf.vf.stab_lsic_reduced_ch(
                                self.pbf.scale_lsic,
                                self.pbf.var_p_[j],
                                self.pbf.alpha[n],
                                mob,
                                res_mass,
                                self.pbf.tau_c[n],
                                self.pbf.rho[n],
                                self.pbf.dx_p[j](M),
                                F=self.pbf.alevar["Fale"],
                            )
                        )
                        self.weakform_stab_rbvms_pprime_reduced_old.append(
                            self.pbf.vf.stab_lsic_reduced_ch(
                                self.pbf.scale_lsic,
                                self.pbf.var_p_[j],
                                self.pbf.alpha_old[n],
                                mob_old,
                                res_mass_old,
                                self.pbf.tau_c_old[n],
                                self.pbf.rho[n],
                                self.pbf.dx_p[j](M),
                                F=self.pbf.alevar["Fale_old"],
                            )
                        )
                        self.weakform_stab_rbvms_pprime_reduced_mid.append(
                            self.pbf.vf.stab_lsic_reduced_ch(
                                self.pbf.scale_lsic,
                                self.pbf.var_p_[j],
                                self.pbf.alpha_mid[n],
                                mob_mid,
                                res_mass_mid,
                                self.pbf.tau_c_mid[n],
                                self.pbf.rho[n],
                                self.pbf.dx_p[j](M),
                                F=self.pbf.alevar["Fale_mid"],
                            )
                        )

            for n, M in enumerate(self.pbf.domain_ids):
                # additional stabilization term that emerges from the velocity and pressure fine scale acting in the phase field equation
                # only include if user deliberately specifies full RBVMS coupling
                if self.pbf.full_rbvms_coupled:
                    # velocity fine scale terms
                    self.weakform_stab_rbvms_vprime_coup += self.pbp.vf.stab_rbvms_vprime(
                        self.pbf.scale_supg,
                        self.pbp.var_phi,
                        self.pbp.phi,
                        self.pbf.rho[n],
                        self.pbf.residual_v_strong[n],
                        self.pbf.tau_m[n],
                        self.pbf.dx(M),
                        w=self.pbp.alevar["w"],
                        F=self.pbp.alevar["Fale"],
                        chi=self.pbf.phasevar["chi"],
                    )
                    self.weakform_stab_rbvms_vprime_coup_old += self.pbp.vf.stab_rbvms_vprime(
                        self.pbf.scale_supg,
                        self.pbp.var_phi,
                        self.pbp.phi_old,
                        self.pbf.rho[n],
                        self.pbf.residual_v_strong_old[n],
                        self.pbf.tau_m_old[n],
                        self.pbf.dx(M),
                        w=self.pbp.alevar["w_old"],
                        F=self.pbp.alevar["Fale_old"],
                        chi=self.pbf.phasevar["chi_old"],
                    )
                    # pressure fine scale terms
                    if self.pbf.continuity_formulation=="conservative" or self.pbf.continuity_formulation=="advective":
                        res_mass = self.pbf.residual_p_strong[n]
                        res_mass_old = self.pbf.residual_p_strong_old[n]
                        res_mass_mid = self.pbf.residual_p_strong_mid[n]
                    elif self.pbf.continuity_formulation=="reduced":
                        res_mass = self.pbf.residual_p_strong[n] + res_p_ch + (drho/rho_bar) * res_phi_strong
                        res_mass_old = self.pbf.residual_p_strong_old[n] + res_p_ch_old + (drho_old/rho_bar) * res_phi_strong_old
                        res_mass_mid = self.pbf.residual_p_strong_mid[n] + res_p_ch_mid + (drho_mid/rho_bar) * res_phi_strong_mid
                    else:
                        raise ValueError("Unknown fluid continuity formulation!")
                    df = list(self.pbp.constitutive_models["MAT" + str(n + 1)]["diffusive_flux"].keys())[0]
                    mob = self.pbp.ma[n].mobility(self.pbp.phi, self.pbp.constitutive_models["MAT" + str(n + 1)]["diffusive_flux"][df])
                    mob_old = self.pbp.ma[n].mobility(self.pbp.phi_old, self.pbp.constitutive_models["MAT" + str(n + 1)]["diffusive_flux"][df])
                    mob_mid = self.pbp.ma[n].mobility(self.pbp.phi_mid, self.pbp.constitutive_models["MAT" + str(n + 1)]["diffusive_flux"][df])
                    self.weakform_stab_rbvms_pprime_coup += self.pbp.vf.stab_rbvms_pprime(
                        self.pbf.scale_lsic,
                        self.pbp.var_phi,
                        self.pbf.alpha[n],
                        mob,
                        res_mass,
                        self.pbf.tau_c[n],
                        self.pbf.rho[n],
                        self.pbf.dx(M),
                        self.pbf.continuity_formulation,
                        F=self.pbf.alevar["Fale"],
                    )
                    self.weakform_stab_rbvms_pprime_coup_old += self.pbp.vf.stab_rbvms_pprime(
                        self.pbf.scale_lsic,
                        self.pbp.var_phi,
                        self.pbf.alpha_old[n],
                        mob_old,
                        res_mass_old,
                        self.pbf.tau_c_old[n],
                        self.pbf.rho[n],
                        self.pbf.dx(M),
                        self.pbf.continuity_formulation,
                        F=self.pbf.alevar["Fale_old"],
                    )

        # add capillary force to fluid momentum
        if self.pbf.ti.res_eval == "trap":
            self.pbf.weakform_v += self.pbf.timefac * self.capillary_force + (1.0 - self.pbf.timefac) * self.capillary_force_old
        if self.pbf.ti.res_eval == "midp":
            self.pbf.weakform_v += self.capillary_force_mid
        if self.pbf.ti.res_eval == "back":
            self.pbf.weakform_v += self.capillary_force

        # add missing LSIC term from reduced mass version - in case full stabilization scheme is used
        if self.pbf.stabilization is not None:
            if self.pbf.have_lsic:
                if self.pbf.continuity_formulation=="reduced" and (self.pbf.scheme_type["res_p"] == "full" or self.pbf.scheme_type["res_p"] == "full_bulk"):
                    # NOTE: Positive sign, in contrast to weak contribution - integration by parts!
                    if self.pbf.ti.res_eval == "trap":
                        self.pbf.weakform_v += self.pbf.timefac * self.deltaW_int_stabredch + (1.0 - self.pbf.timefac) * self.deltaW_int_stabredch_old
                    if self.pbf.ti.res_eval == "midp":
                        self.pbf.weakform_v += self.deltaW_int_stabredch_mid
                    if self.pbf.ti.res_eval == "back":
                        self.pbf.weakform_v += self.deltaW_int_stabredch

                    if self.pbf.full_rbvms_coupled:
                        if not self.pbf.ti.continuity_at_midpoint:
                            self.pbf.weakform_p[n] += self.weakform_stab_rbvms_pprime_reduced[n]
                        else:
                            if self.pbf.ti.res_eval == "trap":
                                self.pbf.weakform_p[n] += (self.pbf.timefac * self.weakform_stab_rbvms_pprime_reduced[n] + (1.0 - self.pbf.timefac) * self.weakform_stab_rbvms_pprime_reduced_old[n])
                            if self.pbf.ti.res_eval == "midp":
                                self.pbf.weakform_p[n] += self.weakform_stab_rbvms_pprime_reduced_mid[n]
                            if self.pbf.ti.res_eval == "back":
                                self.pbf.weakform_p[n] += self.weakform_stab_rbvms_pprime_reduced[n]

            if self.pbf.full_rbvms_coupled:
                # add missing RBVMS fluid residual to phase field weak form stemming from velocity fine scale
                if self.pbp.ti.res_eval == "trap" or self.pbp.ti.res_eval == "midp":  # NOTE: This is treated same for trap and midp (otherwise, need need to re-evaluate all nonlinear fluid terms with the variables at the phase field midpoint...)
                    self.pbp.weakform_phi += self.pbp.timefac * self.weakform_stab_rbvms_vprime_coup + (1.0 - self.pbp.timefac) * self.weakform_stab_rbvms_vprime_coup_old
                if self.pbp.ti.res_eval == "back":
                    self.pbp.weakform_phi += self.weakform_stab_rbvms_vprime_coup
                # additional term from pressure fine scale - if we have LSIC
                if self.pbf.have_lsic:
                    if self.pbp.ti.res_eval == "trap" or self.pbp.ti.res_eval == "midp":  # NOTE: This is treated same for trap and midp (otherwise, need need to re-evaluate all nonlinear fluid terms with the variables at the phase field midpoint...)
                        self.pbp.weakform_phi += self.pbp.timefac * self.weakform_stab_rbvms_pprime_coup + (1.0 - self.pbp.timefac) * self.weakform_stab_rbvms_pprime_coup_old
                    if self.pbp.ti.res_eval == "back":
                        self.pbp.weakform_phi += self.weakform_stab_rbvms_pprime_coup

        if self.pbf.continuity_formulation=="reduced":
            self.deltaW_p_ch, self.deltaW_p_ch_old, self.deltaW_p_ch_mid = [], [], []

            for n, M in enumerate(self.pbf.domain_ids):
                if self.pbf.num_dupl == 1:
                    j = 0
                else:
                    j = n
                self.deltaW_p_ch.append(self.pbf.vf.deltaW_int_pres_reduced_ch(self.pbf.alpha[n], self.pbp.ma[n].diffusive_flux(self.pbp.mu, self.pbp.phi, p=self.pbf.p_[j], F=self.pbf.alevar["Fale"], alpha=self.pbf.alpha[n]), self.pbf.var_p_[j], self.pbf.dx_p[j](M), F=self.pbf.alevar["Fale"]))
                self.deltaW_p_ch_old.append(self.pbf.vf.deltaW_int_pres_reduced_ch(self.pbf.alpha_old[n], self.pbp.ma[n].diffusive_flux(self.pbp.mu_old, self.pbp.phi_old, p=self.pbf.p_old_[j], F=self.pbf.alevar["Fale_old"], alpha=self.pbf.alpha_old[n]), self.pbf.var_p_[j], self.pbf.dx_p[j](M), F=self.pbf.alevar["Fale_old"]))
                self.deltaW_p_ch_mid.append(self.pbf.vf.deltaW_int_pres_reduced_ch(self.pbf.alpha_mid[n], self.pbp.ma[n].diffusive_flux(self.pbf.phasevar["mu_mid"], self.pbf.phasevar["phi_mid"], p=self.pbf.pf_mid_[j], F=self.pbf.alevar["Fale_mid"], alpha=self.pbf.alpha_mid[n]), self.pbf.var_p_[j], self.pbf.dx_p[j](M), F=self.pbf.alevar["Fale_mid"]))

            # add to pressure forms
            for n, M in enumerate(self.pbf.domain_ids):
                if not self.pbf.ti.continuity_at_midpoint:
                    self.pbf.weakform_p[n] -= self.deltaW_p_ch[n]
                else:
                    if self.pbf.ti.res_eval == "trap":
                        self.pbf.weakform_p[n] -= (self.pbf.timefac * self.deltaW_p_ch[n] + (1.0 - self.pbf.timefac) * self.deltaW_p_ch_old[n])
                    if self.pbf.ti.res_eval == "midp":
                        self.pbf.weakform_p[n] -= self.deltaW_p_ch_mid[n]
                    if self.pbf.ti.res_eval == "back":
                        self.pbf.weakform_p[n] -= self.deltaW_p_ch[n]

    def set_variational_forms_jacobian_coupling(self):
        # derivative of fluid momentum w.r.t. phase field
        self.weakform_lin_vphi = ufl.derivative(self.pbf.weakform_v, self.pbp.phi, self.pbp.dphi)
        # derivative of fluid momentum w.r.t. potential
        self.weakform_lin_vmu = ufl.derivative(self.pbf.weakform_v, self.pbp.mu, self.pbp.dmu)
        # derivative of fluid continuity w.r.t. phase field
        self.weakform_lin_pphi = []
        for n in range(self.pbf.num_domains):
            self.weakform_lin_pphi.append(ufl.derivative(self.pbf.weakform_p[n], self.pbp.phi, self.pbp.dphi))
        # derivative of fluid continuity w.r.t. potential - non-zero in reduced-mass formulation
        self.weakform_lin_pmu = []
        for n in range(self.pbf.num_domains):
            self.weakform_lin_pmu.append(ufl.derivative(self.pbf.weakform_p[n], self.pbp.mu, self.pbp.dmu))
        # derivative of phase field w.r.t. fluid velocity
        self.weakform_lin_phiv = ufl.derivative(self.pbp.weakform_phi, self.pbf.v, self.pbf.dv)
        # derivative of phase field w.r.t. fluid pressure (present in some formulations...)
        self.weakform_lin_phip = []
        for j in range(self.pbf.num_dupl):
            self.weakform_lin_phip.append(ufl.derivative(self.pbp.weakform_phi, self.pbf.p_[j], self.pbf.dp_[j]))
        # derivative of potential w.r.t. fluid pressure - only needed for transformation of variables, q = mu + alpha p (not used so far...)
        # self.weakform_lin_mup = []
        # for j in range(self.pbf.num_dupl):
        #     self.weakform_lin_mup.append(ufl.derivative(self.pbp.weakform_mu, self.pbf.p_[j], self.pbf.dp_[j]))

    def compute_stabilization_powers_coup(self, N, t):
        p_stab_vscale_all, p_stab_pscale_all = ufl.as_ufl(0), ufl.as_ufl(0)
        p_stab_lsic_red_ch_all = [None]*self.pbf.num_domains
        # NOTE: residual_p_strong for LSIC currently does not contain reduced continuity terms in case of multiphase flow...
        for n, M in enumerate(self.pbf.domain_ids):
            if self.pbf.num_dupl == 1:
                j = 0
            else:
                j = n
            # if self.pbf.have_lsic:   # TODO: Needs to be fixed!
            #     if self.pbf.continuity_formulation=="reduced" and (self.pbf.scheme_type["res_p"] == "full" or self.pbf.scheme_type["res_p"] == "full_bulk"):
            #         res_mass = self.pbf.residual_p_strong[n] + res_p_ch + (drho/rho_bar) * res_phi_strong
            #         df = list(self.pbp.constitutive_models["MAT" + str(n + 1)]["diffusive_flux"].keys())[0]
            #         mob = self.pbp.ma[n].mobility(self.pbp.phi, self.pbp.constitutive_models["MAT" + str(n + 1)]["diffusive_flux"][df])
            #         p_stab_lsic_red_ch_all[n] = self.pbf.vf.stab_lsic_reduced_ch(
            #             self.pbf.scale_lsic,
            #             self.pbf.var_p_[j],
            #             self.pbf.alpha_mid[n],
            #             mob_mid,
            #             res_mass_mid,
            #             self.pbf.tau_c_mid[n],
            #             self.pbf.rho[n],
            #             self.pbf.dx_p[j](M),
            #             F=self.pbf.alevar["Fale_mid"],
            #         )
            #     p_stab_pscale_all += self.pbp.vf.stab_rbvms_pprime(
            #         self.pbf.scale_lsic,
            #         self.pbp.mu,  # energy-conjugate solution field is chemical potential!
            #         self.pbf.alpha[n],
            #         mob,
            #         res_mass,
            #         self.pbf.tau_c[n],
            #         self.pbf.rho[n],
            #         self.pbf.dx(M),
            #         self.pbf.continuity_formulation,
            #         F=self.pbf.alevar["Fale"],
            #     )
            p_stab_vscale_all += self.pbp.vf.stab_rbvms_vprime(
                self.pbf.scale_supg,
                self.pbp.mu,  # energy-conjugate solution field is chemical potential!
                self.pbp.phi,
                self.pbf.rho[n],
                self.pbf.residual_v_strong[n],
                self.pbf.tau_m[n],
                self.pbf.dx(M),
                w=self.pbp.alevar["w"],
                F=self.pbp.alevar["Fale"],
                chi=self.pbf.phasevar["chi"],
            )

#         if self.have_lsic:
#             p_stab_lsic_red_ch_all = sum(p_stab_lsic_red_ch_all)
#             p_stab_lsic_red_ch = fem.assemble_scalar(fem.form(p_stab_lsic_red_ch_all, entity_maps=self.io.entity_maps))
#             p_stab_lsic_red_ch = self.comm.allgather(p_stab_lsic_red_ch)
#             power_lsic_red_ch = sum(p_stab_lsic_red_ch)
#             self.pbf.io_field.write_output_timeseries(N, t, "fluid_power_lsic_redch", power_lsic_red_ch)
#
#             p_stab_pscale = fem.assemble_scalar(fem.form(p_stab_pscale_all, entity_maps=self.io.entity_maps))
#             p_stab_pscale = self.comm.allgather(p_stab_pscale)
#             power_pscale = sum(p_stab_pscale)
#             self.pbp.io_field.write_output_timeseries(N, t, "phasefield_power_pscale_coup", power_pscale)

        p_stab_vscale = fem.assemble_scalar(fem.form(p_stab_vscale_all, entity_maps=self.io.entity_maps))
        p_stab_vscale = self.comm.allgather(p_stab_vscale)
        power_vscale = sum(p_stab_vscale)
        self.pbp.io_field.write_output_timeseries(N, t, "phasefield_power_vscale_coup", power_vscale)

    def set_problem_residual_jacobian_forms(self, pre=False):
        # fluid + phasefield
        self.pbf.set_problem_residual_jacobian_forms(pre=pre)
        self.pbp.set_problem_residual_jacobian_forms()
        self.set_problem_residual_jacobian_forms_coupling()

    def set_problem_residual_jacobian_forms_coupling(self):
        ts = time.time()
        utilities.print_status(
            "FEM form compilation for fluid-phasefield coupling...",
            self.comm,
            e=" ",
        )

        self.jac_vphi = fem.form(self.weakform_lin_vphi, entity_maps=self.io.entity_maps)
        self.jac_vmu = fem.form(self.weakform_lin_vmu, entity_maps=self.io.entity_maps)
        self.jac_phiv = fem.form(self.weakform_lin_phiv, entity_maps=self.io.entity_maps)

        if not bool(self.pbf.io.duplicate_mesh_domains):
            self.weakform_lin_pphi = sum(self.weakform_lin_pphi)
            self.weakform_lin_pmu = sum(self.weakform_lin_pmu)
            self.weakform_lin_phip = sum(self.weakform_lin_phip)
            # self.weakform_lin_mup = sum(self.weakform_lin_mup)

        self.jac_pphi = fem.form(self.weakform_lin_pphi, entity_maps=self.io.entity_maps)
        self.jac_pmu = fem.form(self.weakform_lin_pmu, entity_maps=self.io.entity_maps)
        self.jac_phip = fem.form(self.weakform_lin_phip, entity_maps=self.io.entity_maps)
        # self.jac_mup = fem.form(self.weakform_lin_mup, entity_maps=self.io.entity_maps)
        if self.pbf.num_dupl > 1:
            self.jac_phip_ = [self.jac_phip]
            # self.jac_mup_ = [self.jac_mup]
            self.jac_pphi_, self.jac_pmu_ = [], []
            for j in range(self.pbf.num_dupl):
                self.jac_pphi_.append([self.jac_pphi[j]])
                self.jac_pmu_.append([self.jac_pmu[j]])

        te = time.time() - ts
        utilities.print_status("t = %.4f s" % (te), self.comm)

    def set_problem_vector_matrix_structures(self):
        self.pbf.set_problem_vector_matrix_structures()
        self.pbp.set_problem_vector_matrix_structures()
        self.set_problem_vector_matrix_structures_coupling()

    def set_problem_vector_matrix_structures_coupling(self):
        ts = time.time()
        utilities.print_status("Creating vector and matrix data structures for fluid-phasefield coupling...", self.pbase.comm, e=" ")

        self.K_vphi = fem.petsc.assemble_matrix(self.jac_vphi, self.pbf.dbcs)
        self.K_vphi.assemble()
        self.K_vmu = fem.petsc.assemble_matrix(self.jac_vmu, self.pbf.dbcs)
        self.K_vmu.assemble()
        self.K_phiv = fem.petsc.assemble_matrix(self.jac_phiv, self.pbp.dbcs)
        self.K_phiv.assemble()
        if self.pbf.num_dupl > 1:
            self.K_pphi = fem.petsc.assemble_matrix(self.jac_pphi_, self.pbf.dbcs_pres)
            self.K_pmu = fem.petsc.assemble_matrix(self.jac_pmu_, self.pbf.dbcs_pres)
            self.K_phip = fem.petsc.assemble_matrix(self.jac_phip_, self.pbp.dbcs)
            # self.K_mup = fem.petsc.assemble_matrix(self.jac_mup_, [])
        else:
            self.K_pphi = fem.petsc.assemble_matrix(self.jac_pphi, self.pbf.dbcs_pres)
            self.K_pmu = fem.petsc.assemble_matrix(self.jac_pmu, self.pbf.dbcs_pres)
            self.K_phip = fem.petsc.assemble_matrix(self.jac_phip, self.pbp.dbcs)
            # self.K_mup = fem.petsc.assemble_matrix(self.jac_mup, [])
        self.K_pphi.assemble()
        self.K_pmu.assemble()
        self.K_phip.assemble()
        # self.K_mup.assemble()

        te = time.time() - ts
        utilities.print_status("t = %.4f s" % (te), self.comm)

    def assemble_residual(self, t, subsolver=None):
        self.pbf.assemble_residual(t)
        self.pbp.assemble_residual(t)
        self.assemble_residual_coupling(t)

        self.r_list[0] = self.pbf.r_list[0]
        self.r_list[1] = self.pbf.r_list[1]
        self.r_list[2] = self.pbp.r_list[0]
        self.r_list[3] = self.pbp.r_list[1]

    def assemble_residual_coupling(self, t, subsolver=None):
        pass

    def assemble_stiffness(self, t, subsolver=None):
        self.pbf.assemble_stiffness(t)
        self.pbp.assemble_stiffness(t)
        self.assemble_stiffness_coupling(t)

        # fluid momentum
        self.K_list[0][0] = self.pbf.K_list[0][0]  # w.r.t. velocity
        self.K_list[0][1] = self.pbf.K_list[0][1]  # w.r.t. pressure
        self.K_list[0][2] = self.K_vphi            # w.r.t. phase
        self.K_list[0][3] = self.K_vmu             # w.r.t. potential
        # fluid continuity
        self.K_list[1][0] = self.pbf.K_list[1][0]  # w.r.t. velocity
        self.K_list[1][1] = self.pbf.K_list[1][1]  # w.r.t. pressure
        self.K_list[1][2] = self.K_pphi            # w.r.t. phase
        self.K_list[1][3] = self.K_pmu             # w.r.t. potential

        # phase field
        self.K_list[2][0] = self.K_phiv            # w.r.t. velocity
        self.K_list[2][1] = self.K_phip            # w.r.t. pressure
        self.K_list[2][2] = self.pbp.K_list[0][0]  # w.r.t. phase
        self.K_list[2][3] = self.pbp.K_list[0][1]  # w.r.t. potential

        # potential
        self.K_list[3][2] = self.pbp.K_list[1][0]  # w.r.t. phase
        self.K_list[3][3] = self.pbp.K_list[1][1]  # w.r.t. potential
        # self.K_list[3][1] = self.K_mup             # w.r.t. pressure

    def assemble_stiffness_coupling(self, t):
        # derivative of fluid momentum w.r.t. phase
        self.K_vphi.zeroEntries()
        fem.petsc.assemble_matrix(self.K_vphi, self.jac_vphi, self.pbf.dbcs)
        self.K_vphi.assemble()

        # derivative of fluid momentum w.r.t. potential
        self.K_vmu.zeroEntries()
        fem.petsc.assemble_matrix(self.K_vmu, self.jac_vmu, self.pbf.dbcs)
        self.K_vmu.assemble()

        # derivative of fluid continuity w.r.t. phase
        self.K_pphi.zeroEntries()
        fem.petsc.assemble_matrix(self.K_pphi, self.jac_pphi, self.pbf.dbcs_pres)
        self.K_pphi.assemble()

        # derivative of fluid continuity w.r.t. potential
        self.K_pmu.zeroEntries()
        fem.petsc.assemble_matrix(self.K_pmu, self.jac_pmu, self.pbf.dbcs_pres)
        self.K_pmu.assemble()

        # derivative of phase field w.r.t. fluid velocity
        self.K_phiv.zeroEntries()
        fem.petsc.assemble_matrix(self.K_phiv, self.jac_phiv, self.pbp.dbcs)
        self.K_phiv.assemble()

        # derivative of phase field w.r.t. fluid pressure (for some formulations...)
        self.K_phip.zeroEntries()
        if self.pbf.num_dupl > 1:
            fem.petsc.assemble_matrix(self.K_phip, self.jac_phip_, self.pbp.dbcs)
        else:
            fem.petsc.assemble_matrix(self.K_phip, self.jac_phip, self.pbp.dbcs)
        self.K_phip.assemble()

        # self.K_mup.zeroEntries()
        # if self.pbf.num_dupl > 1:
        #     fem.petsc.assemble_matrix(self.K_mup, self.jac_mup_, [])
        # else:
        #     fem.petsc.assemble_matrix(self.K_mup, self.jac_mup, [])
        # self.K_mup.assemble()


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
            offset_phi = self.pbp.phi.x.petsc_vec.getOwnershipRange()[0] + self.pbp.mu.x.petsc_vec.getOwnershipRange()[0]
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

        ilist = [iset_v, iset_p, iset_phi, iset_mu]

        return ilist

    ### now the base routines for this problem

    def read_restart(self, sname, N):
        self.pbf.read_restart(sname, N)
        self.pbp.read_restart(sname, N)

    def evaluate_initial(self):
        self.pbf.evaluate_initial()
        self.pbp.evaluate_initial()

    def write_output_ini(self):
        self.pbf.write_output_ini()
        self.pbp.write_output_ini()

    def write_output_pre(self):
        self.pbf.write_output_pre()
        self.pbp.write_output_pre()

    def evaluate_pre_solve(self, t, N, dt, om=1.0):
        self.pbf.evaluate_pre_solve(t, N, dt, om=om)
        self.pbp.evaluate_pre_solve(t, N, dt, om=om)

    def evaluate_post_solve(self, t, N):
        self.pbf.evaluate_post_solve(t, N)
        self.pbp.evaluate_post_solve(t, N)
        self.evaluate_post_solve_coupling(t, N)

    def evaluate_post_solve_coupling(self, t, N):
        if "stabilization_powers" in self.pbf.results_to_write and self.pbf.stabilization is not None:
            if self.pbf.full_rbvms_coupled:
                self.compute_stabilization_powers_coup(N, t)

    def set_output_state(self, N):
        self.pbf.set_output_state(N)
        self.pbp.set_output_state(N)

    def write_output(self, N, t, msh=False):
        self.pbf.write_output(N=N, t=t)
        self.pbp.write_output(N=N, t=t)

    def update(self):
        # update time step - fluid and phasefield
        self.pbf.update()
        self.pbp.update()

    def print_to_screen(self):
        self.pbf.print_to_screen()
        self.pbp.print_to_screen()

    def induce_state_change(self):
        self.pbf.induce_state_change()
        self.pbp.induce_state_change()

    def write_restart(self, sname, N, force=False):
        self.pbf.write_restart(sname, N, force=force)
        self.pbp.write_restart(sname, N, force=force)

    def check_abort(self, t):
        return False

    def destroy(self):
        self.pbf.destroy()
        self.pbp.destroy()


class FluidmechanicsMultiphaseSolver(solver_base):
    def initialize_nonlinear_solver(self):
        self.pb.set_problem_residual_jacobian_forms(pre=self.pb.pbf.pre)
        self.pb.set_problem_vector_matrix_structures()

        self.evaluate_assemble_system_initial()

        # initialize nonlinear solver class
        self.solnln = solver_nonlin.solver_nonlinear([self.pb], self.solver_params)

    def solve_initial_state(self):
        # in case we want to prestress with MULF (Gee et al. 2010) prior to solving the FrSI problem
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
            weakform_a = self.pb.pbf.deltaW_kin_old + self.pb.pbf.deltaW_int_old - self.pb.pbf.deltaW_ext_old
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

        # TODO: Check if reasonable!
        # if self.pb.pbase.restart_step == 0:
        #     # solve initial CH state mu_0
        #     ts = time.time()
        #     utilities.print_status(
        #         "Setting forms and solving for consistent initial potential...",
        #         self.pb.pbase.comm,
        #         e=" ",
        #     )
        #     # weak jacobian form at initial state for consistent initial potential solve
        #     weakform_lin_mumu = ufl.derivative(self.pb.pbp.potential_old, self.pb.pbp.mu_old, self.pb.pbp.dmu)  # actually linear in mu_old

        #     # solve for consistent initial potential mu_old
        #     res_mu, jac_mumu = fem.form(self.pb.pbp.potential_old), fem.form(weakform_lin_mumu)
        #     self.solnln.solve_consistent_init(res_mu, jac_mumu, self.pb.pbp.mu_old)

        #     te = time.time() - ts
        #     utilities.print_status("t = %.4f s" % (te), self.pb.pbase.comm)

    def solve_nonlinear_problem(self, t, N):
        self.solnln.newton(t, N)

    def print_timestep_info(self, N, t, dt, Nmax, ni, li, wt):
        # print time step info to screen
        self.pb.pbf.ti.print_timestep(N, t, dt, Nmax, self.solnln.lsp, ni=ni, li=li, wt=wt)
