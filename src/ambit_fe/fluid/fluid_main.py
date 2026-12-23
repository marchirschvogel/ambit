#!/usr/bin/env python3

# Copyright (c) 2019-2026, Dr.-Ing. Marc Hirschvogel
# All rights reserved.

# This source code is licensed under the MIT-style license found in the
# LICENSE file in the root directory of this source tree.

import time
import os
import inspect
import numpy as np
from dolfinx import fem, mesh
import dolfinx.fem.petsc
import ufl
from petsc4py import PETSc

from . import fluid_kinematics_constitutive
from . import fluid_variationalform
from . import fluid_io
from .. import timeintegration
from .. import utilities
from .. import boundaryconditions
from .. import meshutils, expression, ioparams
from ..solver import solver_nonlin
from ..solver.projection import project
from ..solid.solid_material import activestress_activation

from ..base import problem_base, solver_base

"""
Fluid mechanics, governed by incompressible Navier-Stokes equations:

\begin{align}
\rho \left(\frac{\partial\boldsymbol{v}}{\partial t} + \left(\boldsymbol{\nabla}\boldsymbol{v}\right) \boldsymbol{v}\right) = \boldsymbol{\nabla} \cdot \boldsymbol{\sigma} + \hat{\boldsymbol{b}} \quad \text{in} \; \Omega \times [0, T] \\
\boldsymbol{\nabla} \cdot \boldsymbol{v} = 0 \quad \text{in} \; \Omega \times [0, T]
\end{align}
"""


class FluidmechanicsProblem(problem_base):
    def __init__(
        self,
        pbase,
        io_params,
        time_params,
        fem_params,
        constitutive_models,
        bc_dict,
        time_curves,
        io,
        mor_params={},
        is_ale=False,
        is_multiphase=False,
    ):
        self.pbase = pbase

        # pointer to communicator
        self.comm = self.pbase.comm

        self.time_params = time_params[0]
        self.fem_params = fem_params[0]
        self.bc_dict = bc_dict[0]

        ioparams.check_params_fem_fluid(self.fem_params)
        ioparams.check_params_time_fluid(self.time_params)

        self.problem_physics = "fluid"

        if isinstance(io_params["results_to_write"], list):
            self.results_to_write = io_params["results_to_write"]
        elif isinstance(io_params["results_to_write"], dict):
            self.results_to_write = io_params["results_to_write"][self.problem_physics]
        else:
            raise RuntimeError("Unknown instance of results_to_write!")

        self.io = io
        self.io_field = fluid_io.IO_fluid(self)

        self.is_ale = is_ale
        self.is_multiphase = is_multiphase

        self.order_vel = self.fem_params["order_vel"]
        self.order_pres = self.fem_params["order_pres"]
        self.quad_degree = self.fem_params["quad_degree"]

        # collect relevant domain data and mesh
        self.domain_ids = self.io.domain_ids[self.io.m_id_fluid]
        self.num_domains = self.io.num_domains[self.io.m_id_fluid]
        self.mesh = self.io.mesh_[self.io.m_id_fluid]
        # define time step and step ratio as dolfinx constants
        self.dt = fem.Constant(self.mesh, PETSc.ScalarType(self.pbase.dt))
        self.om = fem.Constant(self.mesh, PETSc.ScalarType(1.0))
        # mesh tags for DBCs
        self.mt_d, self.mt_b, self.mt_sb = self.io.mt_d_[self.io.m_id_fluid], self.io.mt_b_[self.io.m_id_fluid], self.io.mt_sb_[self.io.m_id_fluid]
        # global measures for weak BCs
        self.dx, self.bmeasures = self.io.dx, self.io.bmeasures
        # results files dictionary for I/O
        self.resultsfiles = {}

        self.constitutive_models = utilities.mat_params_to_dolfinx_constant(constitutive_models[0], self.mesh)

        # collect domain data
        self.rho = [[] for _ in range(len(self.domain_ids))]
        for n, M in enumerate(self.domain_ids):
            # data for inertial forces: density
            if not self.is_multiphase:
                self.rho[n].append(self.constitutive_models["MAT" + str(n + 1)]["inertia"]["rho"])
            else:
                self.rho[n].append(self.constitutive_models["MAT" + str(n + 1)]["inertia"]["rho1"])
                self.rho[n].append(self.constitutive_models["MAT" + str(n + 1)]["inertia"]["rho2"])

        self.momentum_formulation = self.fem_params.get("momentum_formulation", "advective")
        self.continuity_formulation = self.fem_params.get("continuity_formulation", "advective")
        self.fluid_governing_type = self.time_params.get("fluid_governing_type", "navierstokes_transient")
        self.stabilization = self.fem_params.get("stabilization", None)

        self.prestress_initial = self.fem_params.get("prestress_initial", False)
        self.prestress_initial_only = self.fem_params.get("prestress_initial_only", False)
        self.prestress_maxtime = self.pbase.ctrl_params.get("prestress_maxtime", 1.0)
        self.prestress_numstep = self.pbase.ctrl_params.get("prestress_numstep", 1)
        self.prestress_dt = self.pbase.ctrl_params.get("prestress_dt", self.prestress_maxtime / self.prestress_numstep)
        if "prestress_dt" in self.pbase.ctrl_params.keys():
            self.prestress_numstep = int(self.prestress_maxtime / self.prestress_dt)
        self.prestress_ptc = self.fem_params.get("prestress_ptc", False)
        self.prestress_kinetic = self.fem_params.get("prestress_kinetic", "none")
        self.prestress_from_file = self.fem_params.get("prestress_from_file", False)
        self.initial_fluid_pressure = self.fem_params.get("initial_fluid_pressure", [])

        if self.prestress_from_file:
            self.prestress_initial, self.prestress_initial_only = False, False

        self.localsolve = False  # no idea what might have to be solved locally...
        self.sub_solve = False
        self.print_subiter = False
        self.have_condensed_variables = False
        self.dim = self.mesh.geometry.dim

        (
            self.have_flux_monitor,
            self.have_dp_monitor,
            self.have_robin_valve,
            self.have_robin_valve_implicit,
        ) = False, False, False, False

        # dicts for evaluations of surface integrals (fluxes, pressures), to be queried by other models
        self.qv_, self.pu_, self.pd_, self.dp_ = {}, {}, {}, {}
        self.qv_old_, self.pu_old_, self.pd_old_, self.dp_old_ = {}, {}, {}, {}

        # type of discontinuous function spaces
        if (
            str(self.mesh.ufl_cell()) == "tetrahedron"
            or str(self.mesh.ufl_cell()) == "triangle"
            or str(self.mesh.ufl_cell()) == "triangle3D"
        ):
            dg_type = "DG"
            if (self.order_vel > 1 or self.order_pres > 1) and self.quad_degree < 3:
                raise ValueError("Use at least a quadrature degree of 3 or more for higher-order meshes!")
        elif (
            str(self.mesh.ufl_cell()) == "hexahedron"
            or str(self.mesh.ufl_cell()) == "quadrilateral"
            or str(self.mesh.ufl_cell()) == "quadrilateral3D"
        ):
            dg_type = "DQ"
            if (self.order_vel > 1 or self.order_pres > 1) and self.quad_degree < 5:
                raise ValueError("Use at least a quadrature degree of 5 or more for higher-order meshes!")
        else:
            raise NameError("Unknown cell/element type!")

        self.Vex = self.mesh.ufl_domain().ufl_coordinate_element()

        if self.stabilization is None and self.order_vel == self.order_pres:
            raise ValueError(
                "Equal order velocity and pressure interpolation is not recommended for non-stabilized Navier-Stokes!"
            )

        # model order reduction
        self.mor_params = mor_params
        if bool(self.mor_params):
            self.pbase.have_rom = True
        else:
            self.pbase.have_rom = False
        # will be set by solver base class
        self.rom = None

        # ALE fluid problem variables
        self.alevar = {}
        # phasefield variables
        self.phasevar = {}

        # function space for v
        self.V_v = fem.functionspace(
            self.mesh,
            ("Lagrange", self.order_vel, (self.mesh.geometry.dim,)),
        )

        # now collect those for p (pressure space may be duplicate!)
        self.V_p__ = {}

        self.dx_p, self.bmeasures_p = [], []

        if bool(self.io.duplicate_mesh_domains):
            assert self.num_domains > 1

            self.num_dupl = self.num_domains

            for m, mp in enumerate(self.io.duplicate_mesh_domains):
                self.V_p__[m + 1] = fem.functionspace(
                    self.io.submshes_emap[m + 1][0],
                    ("Lagrange", self.order_pres),
                )

                self.dx_p.append(self.dx)
                self.bmeasures_p.append(self.bmeasures)

        else:
            self.num_dupl = 1
            self.V_p_ = [fem.functionspace(self.mesh, ("Lagrange", self.order_pres))]
            self.dx_p.append(self.dx)
            self.bmeasures_p.append(self.bmeasures)

        # continuous tensor and scalar function spaces of order order_vel
        self.V_tensor = fem.functionspace(
            self.mesh,
            (
                "Lagrange",
                self.order_vel,
                (self.mesh.geometry.dim, self.mesh.geometry.dim),
            ),
        )
        self.V_scalar = fem.functionspace(self.mesh, ("Lagrange", self.order_vel))

        # a discontinuous tensor, vector, and scalar function space
        self.Vd_tensor = fem.functionspace(
            self.mesh,
            (
                dg_type,
                self.order_vel - 1,
                (self.mesh.geometry.dim, self.mesh.geometry.dim),
            ),
        )
        self.Vd_vector = fem.functionspace(
            self.mesh,
            (dg_type, self.order_vel - 1, (self.mesh.geometry.dim,)),
        )
        self.Vd_scalar = fem.functionspace(self.mesh, (dg_type, self.order_vel - 1))

        # for output writing - function spaces on the degree of the mesh
        self.mesh_degree = self.mesh._ufl_domain._ufl_coordinate_element._degree
        self.V_out_tensor = fem.functionspace(
            self.mesh,
            (
                "Lagrange",
                self.mesh_degree,
                (self.mesh.geometry.dim, self.mesh.geometry.dim),
            ),
        )
        self.V_out_vector = fem.functionspace(
            self.mesh,
            ("Lagrange", self.mesh_degree, (self.mesh.geometry.dim,)),
        )
        self.V_out_scalar = fem.functionspace(self.mesh, ("Lagrange", self.mesh_degree))

        # coordinate element function space - based on input mesh
        self.Vcoord = fem.functionspace(self.mesh, self.Vex)

        # functions
        self.dv = ufl.TrialFunction(self.V_v)  # Incremental velocity
        self.var_v = ufl.TestFunction(self.V_v)  # Test function
        self.v = fem.Function(self.V_v, name="Velocity")

        # pressure can have duplicate nodes (one variable per domain)
        self.p__, self.p_old__, self.var_p__, self.dp__ = {}, {}, {}, {}
        if self.num_dupl > 1:
            for m, mp in enumerate(self.io.duplicate_mesh_domains):
                self.p__[m + 1] = fem.Function(self.V_p__[m + 1], name="Pressure" + str(m + 1))
                self.dp__[m + 1] = ufl.TrialFunction(self.V_p__[m + 1])  # Incremental pressure
                self.var_p__[m + 1] = ufl.TestFunction(self.V_p__[m + 1])  # Test function
                # values of previous time step
                self.p_old__[m + 1] = fem.Function(self.V_p__[m + 1])
            # make lists
            self.V_p_ = list(self.V_p__.values())
            self.p_, self.dp_, self.var_p_, self.p_old_ = (
                list(self.p__.values()),
                list(self.dp__.values()),
                list(self.var_p__.values()),
                list(self.p_old__.values()),
            )
        else:
            self.p_ = [fem.Function(self.V_p_[0], name="Pressure")]
            self.dp_ = [ufl.TrialFunction(self.V_p_[0])]  # Incremental pressure
            self.var_p_ = [ufl.TestFunction(self.V_p_[0])]  # Test function
            # values of previous time step
            self.p_old_ = [fem.Function(self.V_p_[0])]

        # values of previous time step(s)
        self.v_old = fem.Function(self.V_v)
        self.a_old = fem.Function(self.V_v)
        self.amom_old = [fem.Function(self.V_v) for _ in range(self.num_domains)]  # old state of momentum time derivative d(rho * v)/dt in case of non-constant density
        self.v_veryold = fem.Function(self.V_v)
        self.Jrhodot_m_old = [fem.Function(self.V_scalar) for _ in range(self.num_domains)]  # old state of density time derivative drho/dt or d(J*rho)/dt in momentum
        self.Jrhodot_c_old = [fem.Function(self.V_scalar) for _ in range(self.num_domains)]  # old state of density time derivative drho/dt, d(J*rho)/dt or J derivative dJ/dt in continuity
        # fluid displacement (needed in ALE / FSI)
        self.uf = fem.Function(self.V_v, name="FluidDisplacement")
        self.uf_old = fem.Function(self.V_v)
        self.uf_veryold = fem.Function(self.V_v)
        # active stress for reduced solid
        self.tau_a = fem.Function(self.Vd_scalar, name="tau_a")
        self.tau_a_old = fem.Function(self.Vd_scalar)
        # prestress displacement for FrSI
        if (self.prestress_initial or self.prestress_initial_only) or bool(self.prestress_from_file):
            self.uf_pre = fem.Function(self.V_v, name="Displacement_prestress")
        else:
            self.uf_pre = None
        if (self.prestress_initial or self.prestress_initial_only) and self.pbase.restart_step == 0:
            self.pre = True
        else:
            self.pre = False

        # for ROM, provide pointers to main variable, its derivative, and possibly its time integrated value
        if self.pbase.have_rom:
            self.xr_, self.xr_old_, self.xrpre_ = self.v, self.v_old, None
            self.xdtr_old_, self.xintr_old_, self.xintrpre_ = (
                self.a_old,
                self.uf_old,
                self.uf_pre,
            )

        # collect references to pressure vectors
        self.pvecs_, self.pvecs_old_ = [], []
        if self.num_dupl > 1:
            for m in range(self.num_dupl):
                self.pvecs_.append(self.p_[m].x.petsc_vec)
                self.pvecs_old_.append(self.p_old_[m].x.petsc_vec)
                # full pressure vectors - dummy function that holds a class variable "vector"
                self.p = expression.function_dummy(self.pvecs_, self.comm)
                self.p_old = expression.function_dummy(self.pvecs_old_, self.comm)
        else:
            self.V_p, self.p, self.p_old = (
                self.V_p_[0],
                self.p_[0],
                self.p_old_[0],
            )  # pointer to first p's...

        # if we want to initialize the pressure (domain wise) with a scalar value - TODO: Move to evaluate initial!!!
        if self.pbase.restart_step == 0:
            if bool(self.initial_fluid_pressure):
                for m in range(self.num_dupl):
                    val = self.initial_fluid_pressure[m]
                    self.p_[m].x.petsc_vec.set(val)
                    self.p_[m].x.petsc_vec.ghostUpdate(
                        addv=PETSc.InsertMode.INSERT,
                        mode=PETSc.ScatterMode.FORWARD,
                    )
                    self.p_old_[m].x.petsc_vec.set(val)
                    self.p_old_[m].x.petsc_vec.ghostUpdate(
                        addv=PETSc.InsertMode.INSERT,
                        mode=PETSc.ScatterMode.FORWARD,
                    )

        if bool(self.prestress_from_file):
            self.io.readfunction(self.uf_pre, self.prestress_from_file[0])
            # if available, we might want to read in the pressure field, too
            if len(self.prestress_from_file) > 1:
                if bool(self.duplicate_mesh_domains):
                    for m, mp in enumerate(self.io.duplicate_mesh_domains):
                        self.io.readfunction(
                            self.p_[m],
                            self.prestress_from_file[1].replace("*", str(m + 1)),
                        )
                        self.io.readfunction(
                            self.p_old_[m],
                            self.prestress_from_file[1].replace("*", str(m + 1)),
                        )
                else:
                    self.io.readfunction(self.p_[0], self.prestress_from_file[1])
                    self.io.readfunction(self.p_old_[0], self.prestress_from_file[1])

        # dictionaries of internal variables
        self.internalvars, self.internalvars_old, self.internalvars_mid = (
            {},
            {},
            {},
        )

        # reference coordinates
        self.x_ref = ufl.SpatialCoordinate(self.mesh)

        self.numdof = self.v.x.petsc_vec.getSize() + self.p.x.petsc_vec.getSize()

        # initialize fluid time-integration class
        self.ti = timeintegration.timeintegration_fluid(
            self.time_params,
            self.dt,
            self.om,
            V=[self.V_v,self.V_scalar],
            time_curves=time_curves,
            t_init=self.pbase.t_init,
            dim=self.dim,
            num_dom=self.num_domains,
            comm=self.comm,
        )

        # continuity should be at midpoint for consistent time-integration in multi-phase flow, when conservative mass formulation is used...
        if self.is_multiphase and self.ti.res_eval != "back" and self.continuity_formulation == "conservative":
            assert(self.ti.continuity_at_midpoint)

        # if shear + volumetric strain rate should be used in constitutive model - required for multiphase and/or compressible flows
        use_generalized_strainrate = False
        if self.is_multiphase:
            use_generalized_strainrate = True

        # get time factors
        self.timefac_m, self.timefac = self.ti.timefactors()

        # initialize kinematics_constitutive class
        self.ki = fluid_kinematics_constitutive.kinematics(self.dim, use_generalized_strainrate, uf_pre=self.uf_pre)

        # initialize material/constitutive classes (one per domain)
        self.ma = []
        for n in range(self.num_domains):
            self.ma.append(
                fluid_kinematics_constitutive.constitutive(self.ki, self.constitutive_models["MAT" + str(n + 1)])
            )

        # initialize fluid variational form class
        if not self.is_ale:
            self.vf = fluid_variationalform.variationalform(
                tstfncs=[self.var_v, self.var_p_],
                n0=self.io.n0,
                formulation=[self.momentum_formulation,self.continuity_formulation,self.ti.discretely_conservative],
            )

        else:
            # fully consistent ALE formulation of Navier-Stokes
            self.vf = fluid_variationalform.variationalform_ale(
                tstfncs=[self.var_v, self.var_p_],
                n0=self.io.n0,
                formulation=[self.momentum_formulation,self.continuity_formulation,self.ti.discretely_conservative],
            )

        # read in fiber data - for reduced solid (FrSI)
        if bool(self.io.fiber_data) and (
            self.pbase.problem_type == "fluid_ale"
            or self.pbase.problem_type == "fluid_ale_flow0d"
            or self.pbase.problem_type == "fluid_ale_constraint"
        ):  # only for FrSI problem
            self.fibarray = ["circ"]
            if len(self.io.fiber_data) > 1:
                self.fibarray.append("long")

            self.fib_func = self.io.readin_fibers(
                self.fibarray,
                self.V_v,
                self.dx,
                self.domain_ids,
                self.order_vel,
            )

        else:
            self.fib_func = None

        # initialize boundary condition class
        self.bc = boundaryconditions.boundary_cond_fluid(
            self,
            self.ti,
            V_field=self.V_v,
            Vdisc_scalar=self.Vd_scalar,
        )

        self.dbcs = []
        self.dbcs_pres = []
        # Dirichlet boundary conditions
        if "dirichlet" in self.bc_dict.keys():
            self.bc.dirichlet_bcs(self.bc_dict["dirichlet"], self.dbcs)
        if "dirichlet_pres" in self.bc_dict.keys(): # for pressure
            for j in range(len(self.V_p_)):
                self.bc.dirichlet_bcs(self.bc_dict["dirichlet_pres"], self.dbcs_pres, V_dbc=self.V_p_[j])

        self.pbrom = self  # self-pointer needed for ROM solver access
        self.pbrom_host = self
        self.V_rom = self.V_v

        # number of fields involved
        self.nfields = 2
        if self.have_robin_valve_implicit:
            self.nfields += 1

        # store some info on variable and equation names (used e.g. in solver print)
        self.var_names = ["v", "p"]
        self.eq_names = ["fluid momentum", "fluid continuity"]

        # residual and matrix lists
        self.r_list, self.r_list_rom = (
            [None] * self.nfields,
            [None] * self.nfields,
        )
        self.K_list, self.K_list_rom = (
            [[None] * self.nfields for _ in range(self.nfields)],
            [[None] * self.nfields for _ in range(self.nfields)],
        )

    def get_problem_var_list(self):
        if self.num_dupl > 1:
            is_ghosted = [1, 2]
        else:
            is_ghosted = [1, 1]
        varlist = [self.v.x.petsc_vec, self.p.x.petsc_vec]

        if self.have_robin_valve_implicit:
            varlist.append(self.z)
            is_ghosted.append(0)

        return varlist, is_ghosted

    # the main function that defines the fluid mechanics problem in terms of symbolic residual and jacobian forms
    def set_variational_forms(self):
        self.set_variational_forms_residual()
        self.set_variational_forms_jacobian()

    def set_variational_forms_residual(self):
        if self.is_ale:
            # mid-point representation of ALE velocity
            self.alevar["w_mid"] = self.timefac * self.alevar["w"] + (1.0 - self.timefac) * self.alevar["w_old"]
            # mid-point representation of ALE deformation gradient - linear in ALE displacement, hence we can combine it like this
            self.alevar["Fale_mid"] = (
                self.timefac * self.alevar["Fale"] + (1.0 - self.timefac) * self.alevar["Fale_old"]
            )
        else:
            # standard Eulerian fluid
            self.alevar["Fale"] = None
            self.alevar["Fale_old"] = None
            self.alevar["Fale_mid"] = None
            self.alevar["w"] = None
            self.alevar["w_old"] = None
            self.alevar["w_mid"] = None

        if self.is_multiphase:
            # fluid mid-point representation of phase field quantities
            self.phasevar["phi_mid"] = self.timefac * self.phasevar["phi"] + (1.0 - self.timefac) * self.phasevar["phi_old"]
            self.phasevar["phidot_mid"] = self.timefac * self.phasevar["phidot"] + (1.0 - self.timefac) * self.phasevar["phidot_old"]
            self.phasevar["mu_mid"] = self.timefac * self.phasevar["mu"] + (1.0 - self.timefac) * self.phasevar["mu_old"]
            # make variable for calculating density time derivative - done in phase field upon generation
            self.phasevar["phi_mid"] = ufl.variable(self.phasevar["phi_mid"])
            # normalized phase variable
            if any(self.phasevar["clip_phi_param_eval"].values()):
                self.phasevar["chi"] = self.chi_clipped(self.phasevar["phi"], self.phasevar["phi_range"][0], self.phasevar["phi_range"][1], self.phasevar["epsilon_clip"], smooth_clip=self.phasevar["smooth_clip"])
                self.phasevar["chi_old"] = self.chi_clipped(self.phasevar["phi_old"], self.phasevar["phi_range"][0], self.phasevar["phi_range"][1], self.phasevar["epsilon_clip"], smooth_clip=self.phasevar["smooth_clip"])
                self.phasevar["chi_mid"] = self.chi_clipped(self.phasevar["phi_mid"], self.phasevar["phi_range"][0], self.phasevar["phi_range"][1], self.phasevar["epsilon_clip"], smooth_clip=self.phasevar["smooth_clip"])
                self.phasevar["chi_veryold"] = self.chi_clipped(self.phasevar["phi_veryold"], self.phasevar["phi_range"][0], self.phasevar["phi_range"][1], self.phasevar["epsilon_clip"], smooth_clip=self.phasevar["smooth_clip"])
            else:
                self.phasevar["chi"] = (self.phasevar["phi"] - self.phasevar["phi_range"][0])/(self.phasevar["phi_range"][1]-self.phasevar["phi_range"][0])
                self.phasevar["chi_old"] = (self.phasevar["phi_old"] - self.phasevar["phi_range"][0])/(self.phasevar["phi_range"][1]-self.phasevar["phi_range"][0])
                self.phasevar["chi_mid"] = (self.phasevar["phi_mid"] - self.phasevar["phi_range"][0])/(self.phasevar["phi_range"][1]-self.phasevar["phi_range"][0])
                self.phasevar["chi_veryold"] = (self.phasevar["phi_veryold"] - self.phasevar["phi_range"][0])/(self.phasevar["phi_range"][1]-self.phasevar["phi_range"][0])
            self.phasevar["chiU"] = (self.phasevar["phi"] - self.phasevar["phi_range"][0])/(self.phasevar["phi_range"][1]-self.phasevar["phi_range"][0])
            self.phasevar["chiU_old"] = (self.phasevar["phi_old"] - self.phasevar["phi_range"][0])/(self.phasevar["phi_range"][1]-self.phasevar["phi_range"][0])
            self.phasevar["chiU_mid"] = (self.phasevar["phi_mid"] - self.phasevar["phi_range"][0])/(self.phasevar["phi_range"][1]-self.phasevar["phi_range"][0])
            self.phasevar["chiU_veryold"] = (self.phasevar["phi_veryold"] - self.phasevar["phi_range"][0])/(self.phasevar["phi_range"][1]-self.phasevar["phi_range"][0])

            if self.phasevar["clip_phi_param_eval"].get("density_mom_dt", False):
                self.chi_mdt, self.chi_mdt_old, self.chi_mdt_veryold, self.chi_mdt_mid = self.phasevar["chi"], self.phasevar["chi_old"], self.phasevar["chi_veryold"], self.phasevar["chi_mid"]
            else:
                self.chi_mdt, self.chi_mdt_old, self.chi_mdt_veryold, self.chi_mdt_mid = self.phasevar["chiU"], self.phasevar["chiU_old"], self.phasevar["chiU_veryold"], self.phasevar["chiU_mid"]

            if self.phasevar["clip_phi_param_eval"].get("density_mom", False):
                self.chi_m, self.chi_m_old, self.chi_m_mid = self.phasevar["chi"], self.phasevar["chi_old"], self.phasevar["chi_mid"]
            else:
                self.chi_m, self.chi_m_old, self.chi_m_mid = self.phasevar["chiU"], self.phasevar["chiU_old"], self.phasevar["chiU_mid"]

            if self.phasevar["clip_phi_param_eval"].get("density_cont", False):
                self.chi_c, self.chi_c_old, self.chi_c_veryold, self.chi_c_mid = self.phasevar["chi"], self.phasevar["chi_old"], self.phasevar["chi_veryold"], self.phasevar["chi_mid"]
            else:
                self.chi_c, self.chi_c_old, self.chi_c_veryold, self.chi_c_mid = self.phasevar["chiU"], self.phasevar["chiU_old"], self.phasevar["chiU_veryold"], self.phasevar["chiU_mid"]  # preferred...

            if self.phasevar["clip_phi_param_eval"].get("density_grav", False):
                self.chi_g, self.chi_g_old, self.chi_g_mid = self.phasevar["chi"], self.phasevar["chi_old"], self.phasevar["chi_mid"]
            else:
                self.chi_g, self.chi_g_old, self.chi_g_mid = self.phasevar["chiU"], self.phasevar["chiU_old"], self.phasevar["chiU_mid"]

            if self.phasevar["clip_phi_param_eval"].get("viscosity", False):
                self.chi_v, self.chi_v_old, self.chi_v_mid = self.phasevar["chi"], self.phasevar["chi_old"], self.phasevar["chi_mid"]
            else:
                self.chi_v, self.chi_v_old, self.chi_v_mid = self.phasevar["chiU"], self.phasevar["chiU_old"], self.phasevar["chiU_mid"]

            # set alpha parameter - for consistent mass-averaged CH-NS
            self.alpha, self.alpha_old, self.alpha_mid = [None]*self.num_domains, [None]*self.num_domains, [None]*self.num_domains
            for n, M in enumerate(self.domain_ids):
                rho = self.vf.get_density(self.rho[n], chi=self.chi_c)
                rho_old = self.vf.get_density(self.rho[n], chi=self.chi_c_old)
                rho_mid = self.vf.get_density(self.rho[n], chi=self.chi_c_mid)
                self.alpha[n] = self.vf.get_alpha_chns(rho, self.phasevar["phi"])
                self.alpha_old[n] = self.vf.get_alpha_chns(rho_old, self.phasevar["phi_old"])
                self.alpha_mid[n] = self.vf.get_alpha_chns(rho_mid, self.phasevar["phi_mid"])
                # self.alpha[n] = self.vf.get_alpha_chns_(self.rho[n])
                # self.alpha_old[n] = self.vf.get_alpha_chns_(self.rho[n])
                # self.alpha_mid[n] = self.vf.get_alpha_chns_(self.rho[n])
        else:
            self.phasevar["phi"] = None
            self.phasevar["phi_old"] = None
            self.phasevar["phi_mid"] = None
            self.phasevar["mu"] = None
            self.phasevar["mu_old"] = None
            self.phasevar["mu_mid"] = None
            self.phasevar["phidot"] = None
            self.phasevar["phidot_old"] = None
            self.phasevar["phidot_mid"] = None
            self.phasevar["chi"], self.phasevar["chiU"] = None, None
            self.phasevar["chi_old"], self.phasevar["chiU_old"] = None, None
            self.phasevar["chi_mid"], self.phasevar["chiU_mid"] = None, None
            self.phasevar["chi_veryold"], self.phasevar["chiU_veryold"] = None, None
            self.chi_mdt, self.chi_mdt_old, self.chi_mdt_veryold, self.chi_mdt_mid = None, None, None, None
            self.chi_m, self.chi_m_old, self.chi_m_mid = None, None, None
            self.chi_c, self.chi_c_old, self.chi_c_veryold, self.chi_c_mid = None, None, None, None
            self.chi_g, self.chi_g_old, self.chi_g_mid = None, None, None
            self.chi_v, self.chi_v_old, self.chi_v_mid = None, None, None

        # set forms for acceleration and fluid displacement
        self.acc = self.ti.set_acc(self.v, self.v_old, self.v_veryold, self.a_old)
        self.ufluid = self.ti.set_uf(self.v, self.v_old, self.uf_old, self.uf_veryold)
        # compile expressions for later updates
        self.acc_expr = fem.Expression(self.acc, self.ti.a_work.function_space.element.interpolation_points)
        self.ufluid_expr = fem.Expression(self.ufluid, self.ti.uf_work.function_space.element.interpolation_points)

        # set mid-point representations
        self.acc_mid = self.timefac_m * self.acc + (1.0 - self.timefac_m) * self.a_old
        self.vel_mid = self.timefac * self.v + (1.0 - self.timefac) * self.v_old
        self.ufluid_mid = self.timefac * self.ufluid + (1.0 - self.timefac) * self.uf_old

        self.pf_mid__ = {}
        if self.num_dupl > 1:
            for m, mp in enumerate(self.io.duplicate_mesh_domains):
                self.pf_mid__[m + 1] = self.timefac * self.p__[m + 1] + (1.0 - self.timefac) * self.p_old__[m + 1]
            # make list
            self.pf_mid_ = list(self.pf_mid__.values())
        else:
            self.pf_mid_ = [self.timefac * self.p_[0] + (1.0 - self.timefac) * self.p_old_[0]]

        self.accmom, self.accmom_expr, self.accmom_mid = [None]*self.num_domains, [None]*self.num_domains, [None]*self.num_domains
        self.Jrhodot_m, self.Jrhodot_m_expr, self.Jrhodot_m_mid = [None]*self.num_domains, [None]*self.num_domains, [None]*self.num_domains
        self.Jrhodot_c, self.Jrhodot_c_expr, self.Jrhodot_c_mid = [None]*self.num_domains, [None]*self.num_domains, [None]*self.num_domains
        for n, M in enumerate(self.domain_ids):
            # density used in dt part of momentum conservation
            rho_m = self.vf.get_density(self.rho[n], chi=self.chi_mdt)
            rho_m_old = self.vf.get_density(self.rho[n], chi=self.chi_mdt_old)
            rho_m_veryold = self.vf.get_density(self.rho[n], chi=self.chi_mdt_veryold)
            # density used in mass conservation / continuity
            rho_c = self.vf.get_density(self.rho[n], chi=self.chi_c)
            rho_c_old = self.vf.get_density(self.rho[n], chi=self.chi_c_old)
            rho_c_veryold = self.vf.get_density(self.rho[n], chi=self.chi_c_veryold)
            # ALE metrics
            if self.is_ale:
                J, J_old, J_veryold = ufl.det(self.alevar["Fale"]), ufl.det(self.alevar["Fale_old"]), ufl.det(self.alevar["Fale_veryold"])
            else:
                J, J_old, J_veryold = 1.0, 1.0, 1.0
            if self.ti.discretely_conservative:
                # set form for time derivative of momentum
                if self.momentum_formulation == "advective":
                    self.accmom[n] = self.ti.set_acc(rho_m*self.v, rho_m*self.v_old, rho_m*self.v_veryold, self.amom_old[n])  # NOTE: Scaling with J done inside advective NS routine!
                elif self.momentum_formulation == "conservative":
                    self.accmom[n] = self.ti.set_acc(J*rho_m*self.v, J_old*rho_m_old*self.v_old, J_veryold*rho_m_veryold*self.v_veryold, self.amom_old[n])
                elif self.momentum_formulation == "energy_split" or self.momentum_formulation == "energy_split_skewsym":
                    # NOTE: Derivative acting on velocity only, multiplied by current density! NOT the full d(rho*v)/dt evolution!
                    # self.accmom[n] = self.ti.set_acc(rho_m*self.v, rho_m*self.v_old, rho_m*self.v_veryold, self.amom_old[n])  # NOTE: Scaling with J done inside advective NS routine!
                    self.accmom[n] = self.ti.set_acc(J*rho_m*self.v, J_old*rho_m_old*self.v_old, J_veryold*rho_m_veryold*self.v_veryold, self.amom_old[n])
                    self.Jrhodot_m[n] = self.ti.update_dvar(J*rho_m, J_old*rho_m_old, self.Jrhodot_m_old[n], self.dt, var_veryold=J_veryold*rho_m_veryold)
                else:
                    raise ValueError("Unknown fluid formulation!")
                # compile expression for later update
                self.accmom_expr[n] = fem.Expression(self.accmom[n], self.ti.amom_work[n].function_space.element.interpolation_points)
                # set mid-point representation
                self.accmom_mid[n] = self.timefac_m * self.accmom[n] + (1.0 - self.timefac_m) * self.amom_old[n]
                # set form for time derivative of density - for conservative continuity formulation
                if self.continuity_formulation=="advective":
                    self.Jrhodot_c[n] = self.ti.update_dvar(rho_c, rho_c_old, self.Jrhodot_c_old[n], self.dt, var_veryold=rho_c_veryold)
                elif self.continuity_formulation=="conservative":
                    self.Jrhodot_c[n] = self.ti.update_dvar(J*rho_c, J_old*rho_c_old, self.Jrhodot_c_old[n], self.dt, var_veryold=J_veryold*rho_c_veryold)
                elif self.continuity_formulation=="reduced":
                    if self.is_ale:  # time-evolved Jdot
                        self.Jrhodot_c[n] = self.ti.update_dvar(J, J_old, self.Jrhodot_c_old[n], self.dt, var_veryold=J_veryold)
                    else:
                        self.Jrhodot_c[n] = fem.Constant(self.ti.Jrhodot_c_work[n].function_space.mesh, 0.0)
                else:
                    raise ValueError("Unknown fluid continuity formulation!")
                # compile expression for later update
                self.Jrhodot_c_expr[n] = fem.Expression(self.Jrhodot_c[n], self.ti.Jrhodot_c_work[n].function_space.element.interpolation_points)
                # set mid-point representation
                self.Jrhodot_c_mid[n] = self.timefac_m * self.Jrhodot_c[n] + (1.0 - self.timefac_m) * self.Jrhodot_c_old[n]
                # only needed for energy-split momentum formulation
                if self.momentum_formulation == "energy_split" or self.momentum_formulation == "energy_split_skewsym":
                    # compile expression for later update
                    self.Jrhodot_m_expr[n] = fem.Expression(self.Jrhodot_m[n], self.ti.Jrhodot_m_work[n].function_space.element.interpolation_points)
                    # set mid-point representation
                    self.Jrhodot_m_mid[n] = self.timefac_m * self.Jrhodot_m[n] + (1.0 - self.timefac_m) * self.Jrhodot_m_old[n]
            else:
                # time derivative of momentum for non-discretely conservative scheme - apply classical product rule
                self.accmom[n] = self.vf.acc_momentum_dt(self.acc, self.v, self.rho[n], w=self.alevar["w"], F=self.alevar["Fale"], phi=self.phasevar["phi"], chi=self.chi_mdt, phidot=self.phasevar["phidot"])
                self.amom_old[n] = self.vf.acc_momentum_dt(self.a_old, self.v_old, self.rho[n], w=self.alevar["w_old"], F=self.alevar["Fale_old"], phi=self.phasevar["phi_old"], chi=self.chi_mdt_old, phidot=self.phasevar["phidot_old"])
                self.accmom_mid[n] = self.vf.acc_momentum_dt(self.acc_mid, self.vel_mid, self.rho[n], w=self.alevar["w_mid"], F=self.alevar["Fale_mid"], phi=self.phasevar["phi_mid"], chi=self.chi_mdt_mid, phidot=self.phasevar["phidot_mid"])
                # time derivative of density (for multiphase fluid) using chain rule
                if self.continuity_formulation=="conservative" or self.continuity_formulation=="advective":
                    self.Jrhodot_c[n] = self.vf.drho_dt(self.rho[n], w=self.alevar["w"], F=self.alevar["Fale"], phi=self.phasevar["phi"], chi=self.chi_c, phidot=self.phasevar["phidot"], frm=self.continuity_formulation)
                    self.Jrhodot_c_old[n] = self.vf.drho_dt(self.rho[n], w=self.alevar["w_old"], F=self.alevar["Fale_old"], phi=self.phasevar["phi_old"], chi=self.chi_c_old, phidot=self.phasevar["phidot_old"], frm=self.continuity_formulation)
                    self.Jrhodot_c_mid[n] = self.vf.drho_dt(self.rho[n], w=self.alevar["w_mid"], F=self.alevar["Fale_mid"], phi=self.phasevar["phi_mid"], chi=self.chi_c_mid, phidot=self.phasevar["phidot_mid"], frm=self.continuity_formulation)
                elif self.continuity_formulation=="reduced":
                    self.Jrhodot_c[n] = self.vf.dJ_dt(w=self.alevar["w"], F=self.alevar["Fale"])
                    self.Jrhodot_c_old[n] = self.vf.dJ_dt(w=self.alevar["w_old"], F=self.alevar["Fale_old"])
                    self.Jrhodot_c_mid[n] = self.vf.dJ_dt(w=self.alevar["w_mid"], F=self.alevar["Fale_mid"])
                else:
                    raise ValueError("Unknown fluid continuity formulation!")
                if self.momentum_formulation == "energy_split" or self.momentum_formulation == "energy_split_skewsym":
                    self.Jrhodot_m[n] = self.vf.drho_dt(self.rho[n], w=self.alevar["w"], F=self.alevar["Fale"], phi=self.phasevar["phi"], chi=self.chi_mdt, phidot=self.phasevar["phidot"], frm="advective")
                    self.Jrhodot_m_old[n] = self.vf.drho_dt(self.rho[n], w=self.alevar["w_old"], F=self.alevar["Fale_old"], phi=self.phasevar["phi_old"], chi=self.chi_mdt_old, phidot=self.phasevar["phidot_old"], frm="advective")
                    self.Jrhodot_m_mid[n] = self.vf.drho_dt(self.rho[n], w=self.alevar["w_mid"], F=self.alevar["Fale_mid"], phi=self.phasevar["phi_mid"], chi=self.chi_mdt_mid, phidot=self.phasevar["phidot_mid"], frm="advective")

        if self.pbase.have_rom:
            self.xdtr_expr, self.xintr_expr = self.acc_expr, self.ufluid_expr

        # kinetic, internal, and pressure virtual power
        self.deltaW_kin, self.deltaW_kin_old, self.deltaW_kin_mid = (
            ufl.as_ufl(0),
            ufl.as_ufl(0),
            ufl.as_ufl(0),
        )
        self.deltaW_int, self.deltaW_int_old, self.deltaW_int_mid = (
            ufl.as_ufl(0),
            ufl.as_ufl(0),
            ufl.as_ufl(0),
        )
        self.deltaW_p, self.deltaW_p_old, self.deltaW_p_mid = [], [], []

        for n, M in enumerate(self.domain_ids):
            if self.num_dupl == 1:
                j = 0
            else:
                j = n

            # kinetic virtual power
            if self.fluid_governing_type == "navierstokes_transient":
                self.deltaW_kin += self.vf.deltaW_kin_navierstokes_transient(
                    self.accmom[n],
                    self.v,
                    self.rho[n],
                    self.Jrhodot_m[n],
                    self.dx(M),
                    w=self.alevar["w"],
                    F=self.alevar["Fale"],
                    chi=self.chi_m,
                )
                self.deltaW_kin_old += self.vf.deltaW_kin_navierstokes_transient(
                    self.amom_old[n],
                    self.v_old,
                    self.rho[n],
                    self.Jrhodot_m_old[n],
                    self.dx(M),
                    w=self.alevar["w_old"],
                    F=self.alevar["Fale_old"],
                    chi=self.chi_m_old,
                )
                self.deltaW_kin_mid += self.vf.deltaW_kin_navierstokes_transient(
                    self.accmom_mid[n],
                    self.vel_mid,
                    self.rho[n],
                    self.Jrhodot_m_mid[n],
                    self.dx(M),
                    w=self.alevar["w_mid"],
                    F=self.alevar["Fale_mid"],
                    chi=self.chi_m_mid,
                )
            elif self.fluid_governing_type == "navierstokes_steady":
                self.deltaW_kin += self.vf.deltaW_kin_navierstokes_steady(
                    self.v,
                    self.rho[n],
                    self.dx(M),
                    F=self.alevar["Fale"],
                    chi=self.chi_m,
                )
                self.deltaW_kin_old += self.vf.deltaW_kin_navierstokes_steady(
                    self.v_old,
                    self.rho[n],
                    self.dx(M),
                    F=self.alevar["Fale_old"],
                    chi=self.chi_m_old,
                )
                self.deltaW_kin_mid += self.vf.deltaW_kin_navierstokes_steady(
                    self.vel_mid,
                    self.rho[n],
                    self.dx(M),
                    F=self.alevar["Fale_mid"],
                    chi=self.chi_m_mid,
                )
            elif self.fluid_governing_type == "stokes_transient":
                self.deltaW_kin += self.vf.deltaW_kin_stokes_transient(
                    self.accmom[n],
                    self.v,
                    self.rho[n],
                    self.dx(M),
                    w=self.alevar["w"],
                    F=self.alevar["Fale"],
                    chi=self.chi_m,
                )
                self.deltaW_kin_old += self.vf.deltaW_kin_stokes_transient(
                    self.amom_old[n],
                    self.v_old,
                    self.rho[n],
                    self.dx(M),
                    w=self.alevar["w_old"],
                    F=self.alevar["Fale_old"],
                    chi=self.chi_m_old,
                )
                self.deltaW_kin_mid += self.vf.deltaW_kin_stokes_transient(
                    self.accmom_mid[n],
                    self.vel_mid,
                    self.rho[n],
                    self.dx(M),
                    w=self.alevar["w_mid"],
                    F=self.alevar["Fale_mid"],
                    chi=self.chi_m_mid,
                )
            elif self.fluid_governing_type == "stokes_steady":
                pass  # no kinetic term to add for steady Stokes flow
            else:
                raise ValueError("Unknown fluid_governing_type!")

            # internal virtual power
            self.deltaW_int += self.vf.deltaW_int(
                self.ma[n].sigma(self.v, self.p_[j], F=self.alevar["Fale"], chi=self.chi_v),
                self.dx(M),
                F=self.alevar["Fale"],
            )
            self.deltaW_int_old += self.vf.deltaW_int(
                self.ma[n].sigma(self.v_old, self.p_old_[j], F=self.alevar["Fale_old"], chi=self.chi_v_old),
                self.dx(M),
                F=self.alevar["Fale_old"],
            )
            self.deltaW_int_mid += self.vf.deltaW_int(
                self.ma[n].sigma(self.vel_mid, self.pf_mid_[j], F=self.alevar["Fale_mid"], chi=self.chi_v_mid),
                self.dx(M),
                F=self.alevar["Fale_mid"],
            )

            # pressure virtual power
            self.deltaW_p.append(
                self.vf.deltaW_int_pres(
                    self.v,
                    self.var_p_[j],
                    self.dx_p[j](M),
                    rho=self.rho[n],
                    w=self.alevar["w"],
                    F=self.alevar["Fale"],
                    chi=self.chi_c,
                    rhodot=self.Jrhodot_c[n],
                )
            )
            self.deltaW_p_old.append(
                self.vf.deltaW_int_pres(
                    self.v_old,
                    self.var_p_[j],
                    self.dx_p[j](M),
                    rho=self.rho[n],
                    w=self.alevar["w_old"],
                    F=self.alevar["Fale_old"],
                    chi=self.chi_c_old,
                    rhodot=self.Jrhodot_c_old[n],
                )
            )
            self.deltaW_p_mid.append(
                self.vf.deltaW_int_pres(
                    self.vel_mid,
                    self.var_p_[j],
                    self.dx_p[j](M),
                    rho=self.rho[n],
                    w=self.alevar["w_mid"],
                    F=self.alevar["Fale_mid"],
                    chi=self.chi_c_mid,
                    rhodot=self.Jrhodot_c_mid[n],
                )
            )

        # external virtual power (from Neumann or Robin boundary conditions, body forces, ...)
        (
            w_neumann,
            w_body,
            w_robin,
            w_stabneumann,
            w_stabneumann_mod,
            w_robin_valve,
            w_membrane,
        ) = (
            ufl.as_ufl(0),
            ufl.as_ufl(0),
            ufl.as_ufl(0),
            ufl.as_ufl(0),
            ufl.as_ufl(0),
            ufl.as_ufl(0),
            ufl.as_ufl(0),
        )
        (
            w_neumann_old,
            w_body_old,
            w_robin_old,
            w_stabneumann_old,
            w_stabneumann_mod_old,
            w_robin_valve_old,
            w_membrane_old,
        ) = (
            ufl.as_ufl(0),
            ufl.as_ufl(0),
            ufl.as_ufl(0),
            ufl.as_ufl(0),
            ufl.as_ufl(0),
            ufl.as_ufl(0),
            ufl.as_ufl(0),
        )
        (
            w_neumann_mid,
            w_body_mid,
            w_robin_mid,
            w_stabneumann_mid,
            w_stabneumann_mod_mid,
            w_robin_valve_mid,
            w_membrane_mid,
        ) = (
            ufl.as_ufl(0),
            ufl.as_ufl(0),
            ufl.as_ufl(0),
            ufl.as_ufl(0),
            ufl.as_ufl(0),
            ufl.as_ufl(0),
            ufl.as_ufl(0),
        )
        if "neumann" in self.bc_dict.keys():
            w_neumann = self.bc.neumann_bcs(
                self.bc_dict["neumann"],
                self.bmeasures,
                F=self.alevar["Fale"],
                funcs_to_update=self.ti.funcs_to_update,
                funcs_to_update_vec=self.ti.funcs_to_update_vec,
                funcsexpr_to_update=self.ti.funcsexpr_to_update,
                funcsexpr_to_update_vec=self.ti.funcsexpr_to_update_vec,
            )
            w_neumann_old = self.bc.neumann_bcs(
                self.bc_dict["neumann"],
                self.bmeasures,
                F=self.alevar["Fale_old"],
                funcs_to_update=self.ti.funcs_to_update_old,
                funcs_to_update_vec=self.ti.funcs_to_update_vec_old,
                funcsexpr_to_update=self.ti.funcsexpr_to_update_old,
                funcsexpr_to_update_vec=self.ti.funcsexpr_to_update_vec_old,
            )
            w_neumann_mid = self.bc.neumann_bcs(
                self.bc_dict["neumann"],
                self.bmeasures,
                F=self.alevar["Fale_mid"],
                funcs_to_update=self.ti.funcs_to_update_mid,
                funcs_to_update_vec=self.ti.funcs_to_update_vec_mid,
                funcsexpr_to_update=self.ti.funcsexpr_to_update_mid,
                funcsexpr_to_update_vec=self.ti.funcsexpr_to_update_vec_mid,
            )
        if "robin" in self.bc_dict.keys():
            w_robin = self.bc.robin_bcs(
                self.bc_dict["robin"],
                self.ufluid,
                self.v,
                self.bmeasures,
                F=self.alevar["Fale"],
                u_pre=self.uf_pre,
            )
            w_robin_old = self.bc.robin_bcs(
                self.bc_dict["robin"],
                self.uf_old,
                self.v_old,
                self.bmeasures,
                F=self.alevar["Fale_old"],
                u_pre=self.uf_pre,
            )
            w_robin_mid = self.bc.robin_bcs(
                self.bc_dict["robin"],
                self.ufluid_mid,
                self.vel_mid,
                self.bmeasures,
                F=self.alevar["Fale_mid"],
                u_pre=self.uf_pre,
            )
        if "stabilized_neumann" in self.bc_dict.keys():
            w_stabneumann = self.bc.stabilized_neumann_bcs(
                self.bc_dict["stabilized_neumann"],
                self.v,
                self.bmeasures,
                wel=self.alevar["w"],
                F=self.alevar["Fale"],
            )
            w_stabneumann_old = self.bc.stabilized_neumann_bcs(
                self.bc_dict["stabilized_neumann"],
                self.v_old,
                self.bmeasures,
                wel=self.alevar["w_old"],
                F=self.alevar["Fale_old"],
            )
            w_stabneumann_mid = self.bc.stabilized_neumann_bcs(
                self.bc_dict["stabilized_neumann"],
                self.vel_mid,
                self.bmeasures,
                wel=self.alevar["w_mid"],
                F=self.alevar["Fale_mid"],
            )
        if "stabilized_neumann_mod" in self.bc_dict.keys():
            w_stabneumann_mod = self.bc.stabilized_neumann_mod_bcs(
                self.bc_dict["stabilized_neumann_mod"],
                self.v,
                self.bmeasures,
                wel=self.alevar["w"],
                F=self.alevar["Fale"],
            )
            w_stabneumann_mod_old = self.bc.stabilized_neumann_mod_bcs(
                self.bc_dict["stabilized_neumann_mod"],
                self.v_old,
                self.bmeasures,
                wel=self.alevar["w_old"],
                F=self.alevar["Fale_old"],
            )
            w_stabneumann_mod_mid = self.bc.stabilized_neumann_mod_bcs(
                self.bc_dict["stabilized_neumann_mod"],
                self.vel_mid,
                self.bmeasures,
                wel=self.alevar["w_mid"],
                F=self.alevar["Fale_mid"],
            )
        if "robin_valve" in self.bc_dict.keys():
            assert self.num_dupl > 1  # only makes sense if we have duplicate pressure domains
            self.have_robin_valve = True
            self.beta_valve, self.beta_valve_old, self.beta_valve_mid = [], [], []
            w_robin_valve = self.bc.robin_valve_bcs(
                self.bc_dict["robin_valve"],
                self.v,
                self.beta_valve,
                [self.bmeasures[1]],
                wel=self.alevar["w"],
                F=self.alevar["Fale"],
            )
            w_robin_valve_old = self.bc.robin_valve_bcs(
                self.bc_dict["robin_valve"],
                self.v_old,
                self.beta_valve_old,
                [self.bmeasures[1]],
                wel=self.alevar["w_old"],
                F=self.alevar["Fale_old"],
            )
            w_robin_valve_mid = self.bc.robin_valve_bcs(
                self.bc_dict["robin_valve"],
                self.vel_mid,
                self.beta_valve_mid,
                [self.bmeasures[1]],
                wel=self.alevar["w_mid"],
                F=self.alevar["Fale_mid"],
            )
            # in case we manna make the min and max values spatially dependent (usage of an expression), prepare some functions
            self.beta_valve_min_expr, self.beta_valve_max_expr = [], []
            for m in range(len(self.bc_dict["robin_valve"])):
                beta_min, beta_max = (
                    self.bc_dict["robin_valve"][m]["beta_min"],
                    self.bc_dict["robin_valve"][m]["beta_max"],
                )
                # check if we have passed an expression (class) or a constant value
                if inspect.isclass(beta_min):
                    self.beta_valve_min_expr.append(beta_min())
                else:
                    self.beta_valve_min_expr.append(expression.template())
                    self.beta_valve_min_expr[-1].val = beta_min
                # check if we have passed an expression (class) or a constant value
                if inspect.isclass(beta_max):
                    self.beta_valve_max_expr.append(beta_max())
                else:
                    self.beta_valve_max_expr.append(expression.template())
                    self.beta_valve_max_expr[-1].val = beta_max
        if "robin_valve_implicit" in self.bc_dict.keys():
            assert self.num_dupl > 1  # only makes sense if we have duplicate pressure domains
            self.have_robin_valve_implicit = True
            raise RuntimeError("Implicit valve law not yet fully implemented!")
            self.state_valve, self.state_valve_old = [], []
            w_robin_valve = self.bc.robin_valve_bcs(
                self.bc_dict["robin_valve_implicit"],
                self.v,
                self.state_valve,
                [self.bmeasures[1]],
                wel=self.alevar["w"],
                F=self.alevar["Fale"],
            )
            w_robin_valve_old = self.bc.robin_valve_bcs(
                self.bc_dict["robin_valve_implicit"],
                self.v_old,
                self.state_valve_old,
                [self.bmeasures[1]],
                wel=self.alevar["w_old"],
                F=self.alevar["Fale_old"],
            )
            w_robin_valve_mid = self.bc.robin_valve_bcs(
                self.bc_dict["robin_valve_implicit"],
                self.vel_mid,
                self.state_valve,
                [self.bmeasures[1]],
                wel=self.alevar["w_mid"],
                F=self.alevar["Fale_mid"],
            )
            self.dbeta_dz_valve = []
            self.dw_robin_valve_dz = []
            for i in range(len(self.beta_valve)):
                self.bc.robin_valve_bcs(
                    self.bc_dict["robin_valve_implicit"],
                    self.v,
                    self.dbeta_dz_valve,
                    [self.bmeasures[1]],
                    wel=self.alevar["w"],
                    F=self.alevar["Fale"],
                    dw=self.dw_robin_valve_dz,
                )
            # reduced valve variables (integrated pressures)
            self.num_valve_coupling_surf = len(self.bc_dict["robin_valve_implicit"])
            self.z, self.z_old = (
                PETSc.Vec().createMPI(size=self.num_valve_coupling_surf),
                PETSc.Vec().createMPI(size=self.num_valve_coupling_surf),
            )
            self.surface_vlv_ids = []
            for i in range(self.num_valve_coupling_surf):
                self.surface_vlv_ids.append(self.bc_dict["robin_valve_implicit"][i]["id"])
        if "flux_monitor" in self.bc_dict.keys():
            self.have_flux_monitor = True
            self.q_, self.q_old_, self.q_mid_ = [], [], []
            self.bc.flux_monitor_bcs(
                self.bc_dict["flux_monitor"],
                self.v,
                self.q_,
                wel=self.alevar["w"],
                F=self.alevar["Fale"],
            )
            self.bc.flux_monitor_bcs(
                self.bc_dict["flux_monitor"],
                self.v_old,
                self.q_old_,
                wel=self.alevar["w_old"],
                F=self.alevar["Fale_old"],
            )
            self.bc.flux_monitor_bcs(
                self.bc_dict["flux_monitor"],
                self.vel_mid,
                self.q_mid_,
                wel=self.alevar["w_mid"],
                F=self.alevar["Fale_mid"],
            )
        if "dp_monitor" in self.bc_dict.keys():
            assert self.num_dupl > 1  # only makes sense if we have duplicate pressure domains
            self.have_dp_monitor = True
            self.a_u_, self.a_d_, self.pint_u_, self.pint_d_ = [], [], [], []
            (
                self.a_u_old_,
                self.a_d_old_,
                self.pint_u_old_,
                self.pint_d_old_,
            ) = (
                [],
                [],
                [],
                [],
            )
            (
                self.a_u_mid_,
                self.a_d_mid_,
                self.pint_u_mid_,
                self.pint_d_mid_,
            ) = (
                [],
                [],
                [],
                [],
            )
            self.bc.dp_monitor_bcs(
                self.bc_dict["dp_monitor"],
                self.a_u_,
                self.a_d_,
                self.pint_u_,
                self.pint_d_,
                self.p__,
                F=self.alevar["Fale"],
            )
            self.bc.dp_monitor_bcs(
                self.bc_dict["dp_monitor"],
                self.a_u_old_,
                self.a_d_old_,
                self.pint_u_old_,
                self.pint_d_old_,
                self.p_old__,
                F=self.alevar["Fale_old"],
            )
            self.bc.dp_monitor_bcs(
                self.bc_dict["dp_monitor"],
                self.a_u_mid_,
                self.a_d_mid_,
                self.pint_u_mid_,
                self.pint_d_mid_,
                self.pf_mid__,
                F=self.alevar["Fale_mid"],
            )

        self.mem_active_stress = [False]

        # reduced-solid for FrSI problem
        if "membrane" in self.bc_dict.keys():
            self.mem_active_stress, self.mem_active_stress_type = (
                [False] * len(self.bc_dict["membrane"]),
                ["ode"] * len(self.bc_dict["membrane"]),
            )

            (
                self.internalvars["tau_a"],
                self.internalvars_old["tau_a"],
                self.internalvars_mid["tau_a"],
            ) = (
                self.tau_a,
                self.tau_a_old,
                self.timefac * self.tau_a + (1.0 - self.timefac) * self.tau_a_old,
            )

            (
                self.actstress,
                self.act_curve,
                self.wallfields,
                self.actweights,
            ) = (
                [],
                [],
                [],
                [],
            )
            for nm in range(len(self.bc_dict["membrane"])):
                if "active_stress" in self.bc_dict["membrane"][nm]["params"].keys():
                    self.mem_active_stress[nm] = True

                    try:
                        self.mem_active_stress_type[nm] = self.bc_dict["membrane"][nm]["params"]["active_stress"][
                            "type"
                        ]
                    except:
                        pass  # default is 'ode'

                    if self.mem_active_stress_type[nm] == "ode":
                        self.act_curve.append(fem.Function(self.Vd_scalar))
                        self.ti.funcs_to_update.append(
                            {
                                self.act_curve[-1]: self.ti.timecurves(
                                    self.bc_dict["membrane"][nm]["params"]["active_stress"]["activation_curve"]
                                )
                            }
                        )
                        self.ti.funcs_to_update_old.append(
                            {None: -1}
                        )  # not needed, since tau_a_old <- tau_a at end of time step
                        # the active stress ODE class
                        self.actstress.append(
                            activestress_activation(
                                self.bc_dict["membrane"][nm]["params"]["active_stress"],
                                self.act_curve[-1],
                                x_ref=self.x_ref,
                            )
                        )
                    elif (
                        self.mem_active_stress_type[nm] == "prescribed"
                    ):  # here we use act_curve as the prescibed stress directly
                        self.act_curve.append(fem.Function(self.Vd_scalar))
                        self.ti.funcs_to_update.append(
                            {
                                self.act_curve[-1]: self.ti.timecurves(
                                    self.bc_dict["membrane"][nm]["params"]["active_stress"]["prescribed_curve"]
                                )
                            }
                        )
                        self.ti.funcs_to_update_old.append(
                            {None: -1}
                        )  # not needed, since tau_a_old <- tau_a at end of time step
                    else:
                        raise NameError("Unknown active stress type for membrane!")

                    if "weight" in self.bc_dict["membrane"][nm]["params"]["active_stress"].keys():
                        # active stress weighting for reduced solid
                        wact_func = fem.Function(self.V_scalar)
                        self.io.readfunction(
                            wact_func,
                            self.bc_dict["membrane"][nm]["params"]["active_stress"]["weight"],
                        )
                        self.actweights.append(wact_func)
                    else:
                        self.actweights.append(None)
                else:
                    self.actweights.append(None)

                if "field" in self.bc_dict["membrane"][nm]["params"]["h0"].keys():
                    # wall thickness field for reduced solid
                    h0_func = fem.Function(self.V_scalar)
                    self.io.readfunction(
                        h0_func,
                        self.bc_dict["membrane"][nm]["params"]["h0"]["field"],
                    )
                    self.wallfields.append(h0_func)
                else:
                    self.wallfields.append(None)

            (
                w_membrane,
                self.idmem,
                self.bstress,
                self.bstrainenergy,
                self.bintpower,
            ) = self.bc.membranesurf_bcs(
                self.bc_dict["membrane"],
                self.ufluid,
                self.v,
                self.acc,
                self.bmeasures,
                ivar=self.internalvars,
                wallfields=self.wallfields,
                actweights=self.actweights,
            )
            w_membrane_old, _, _, _, _ = self.bc.membranesurf_bcs(
                self.bc_dict["membrane"],
                self.uf_old,
                self.v_old,
                self.a_old,
                self.bmeasures,
                ivar=self.internalvars_old,
                wallfields=self.wallfields,
                actweights=self.actweights,
            )
            w_membrane_mid, _, _, _, _ = self.bc.membranesurf_bcs(
                self.bc_dict["membrane"],
                self.ufluid_mid,
                self.vel_mid,
                self.acc_mid,
                self.bmeasures,
                ivar=self.internalvars_mid,
                wallfields=self.wallfields,
                actweights=self.actweights,
            )

        (
            w_neumann_prestr,
            self.deltaW_prestr_kin,
            self.deltaW_prestr_int,
            self.deltaW_p_prestr,
        ) = ufl.as_ufl(0), ufl.as_ufl(0), ufl.as_ufl(0), []
        if self.prestress_initial or self.prestress_initial_only:
            self.acc_prestr = (self.v - self.v_old) / self.prestress_dt  # in case acceleration is used (for kinetic prestress option)
            for n, M in enumerate(self.domain_ids):
                if self.num_dupl == 1:
                    j = 0
                else:
                    j = n

                self.deltaW_prestr_int += self.vf.deltaW_int(
                    self.ma[n].sigma(self.v, self.p_[j], F=self.alevar["Fale"], chi=self.phasevar["chi"]),
                    self.dx(M),
                    F=self.alevar["Fale"],
                )
                self.deltaW_p_prestr.append(
                    self.vf.deltaW_int_pres(
                        self.v,
                        self.var_p_[j],
                        self.dx(M),
                        rho=self.rho[n],
                        w=self.alevar["w"],
                        F=self.alevar["Fale"],
                        chi=self.phasevar["chiU"],
                        rhodot=self.Jrhodot_c[n],
                    )
                )
                # it seems that we need some slight inertia for this to work smoothly, so let's use transient Stokes here (instead of steady Navier-Stokes or steady Stokes...)
                if self.prestress_kinetic == "navierstokes_transient":
                    self.deltaW_prestr_kin += self.vf.deltaW_kin_navierstokes_transient(
                        self.rho[n][0]*self.acc_prestr,
                        self.v,
                        self.rho[n],
                        self.Jrhodot_m[n],
                        self.dx(M),
                        w=self.alevar["w"],
                        F=self.alevar["Fale"],
                        chi=self.chi_m,
                    )
                elif self.prestress_kinetic == "navierstokes_steady":
                    self.deltaW_prestr_kin += self.vf.deltaW_kin_navierstokes_steady(
                        self.v,
                        self.rho[n],
                        self.dx(M),
                        F=self.alevar["Fale"],
                        chi=self.chi_m,
                    )
                elif self.prestress_kinetic == "stokes_transient":
                    self.deltaW_prestr_kin += self.vf.deltaW_kin_stokes_transient(
                        self.rho[n][0]*self.acc_prestr,
                        self.v,
                        self.rho[n],
                        self.dx(M),
                        w=self.alevar["w"],
                        F=self.alevar["Fale"],
                        chi=self.chi_m,
                    )
                elif self.prestress_kinetic == "none":
                    pass
                else:
                    raise ValueError(
                        "Unknown prestress_kinetic option. Choose either 'navierstokes_transient', 'navierstokes_steady', 'stokes_transient', or 'none'."
                    )
            if "neumann_prestress" in self.bc_dict.keys():
                w_neumann_prestr = self.bc.neumann_prestress_bcs(
                    self.bc_dict["neumann_prestress"],
                    self.bmeasures,
                    funcs_to_update=self.ti.funcs_to_update_pre,
                    funcs_to_update_vec=self.ti.funcs_to_update_vec_pre,
                    funcsexpr_to_update=self.ti.funcsexpr_to_update_pre,
                    funcsexpr_to_update_vec=self.ti.funcsexpr_to_update_vec_pre,
                )
            if "membrane" in self.bc_dict.keys():
                self.ufluid_prestr = (
                    self.v * self.prestress_dt
                )  # only incremental displacement needed, since MULF update actually yields a zero displacement after the step
                w_membrane_prestr, _, _, _, _ = self.bc.membranesurf_bcs(
                    self.bc_dict["membrane"],
                    self.ufluid_prestr,
                    self.v,
                    self.acc_prestr,
                    self.bmeasures,
                    ivar=self.internalvars,
                    wallfields=self.wallfields,
                )
            self.deltaW_prestr_ext = (
                w_neumann_prestr + w_robin + w_stabneumann + w_stabneumann_mod + w_membrane_prestr + w_robin_valve
            )
        else:
            assert "neumann_prestress" not in self.bc_dict.keys()

        # now take care of body forces - collect forces first, later dot with test function and integrate over domain (since forces can enter strong residual expressions in case of residual-based stabilization)
        self.f_body, f_body_old, f_body_mid = [], [], []
        for n, M in enumerate(self.domain_ids):
            if "bodyforce" in self.constitutive_models["MAT" + str(n + 1)].keys():
                self.f_body.append(self.bc.bodyforce(
                    self.constitutive_models["MAT" + str(n + 1)]["bodyforce"],
                    self.dx(M),
                    self.rho[n],
                    F=self.alevar["Fale"],
                    chi=self.chi_g,
                    funcs_to_update=self.ti.funcs_to_update,
                    funcsexpr_to_update=self.ti.funcsexpr_to_update,
                    return_type="strong",
                ))
                f_body_old.append(self.bc.bodyforce(
                    self.constitutive_models["MAT" + str(n + 1)]["bodyforce"],
                    self.dx(M),
                    self.rho[n],
                    F=self.alevar["Fale_old"],
                    chi=self.chi_g_old,
                    funcs_to_update=self.ti.funcs_to_update_old,
                    funcsexpr_to_update=self.ti.funcsexpr_to_update_old,
                    return_type="strong",
                ))
                f_body_mid.append(self.bc.bodyforce(
                    self.constitutive_models["MAT" + str(n + 1)]["bodyforce"],
                    self.dx(M),
                    self.rho[n],
                    F=self.alevar["Fale_mid"],
                    chi=self.chi_g_mid,
                    funcs_to_update=self.ti.funcs_to_update_mid,
                    funcsexpr_to_update=self.ti.funcsexpr_to_update_mid,
                    return_type="strong",
                ))
            else:
                self.f_body.append(ufl.constantvalue.zero(self.dim))
                f_body_old.append(ufl.constantvalue.zero(self.dim))
                f_body_mid.append(ufl.constantvalue.zero(self.dim))

        # now calculate body force virtual work
        for n, M in enumerate(self.domain_ids):
            if "bodyforce" in self.constitutive_models["MAT" + str(n + 1)].keys():
                w_body += ufl.dot(self.f_body[n], self.var_v) * self.dx(M)
                w_body_old += ufl.dot(f_body_old[n], self.var_v) * self.dx(M)
                w_body_mid += ufl.dot(f_body_mid[n], self.var_v) * self.dx(M)

        self.deltaW_ext = w_neumann + w_body + w_robin + w_stabneumann + w_stabneumann_mod + w_membrane + w_robin_valve
        self.deltaW_ext_old = (
            w_neumann_old
            + w_body_old
            + w_robin_old
            + w_stabneumann_old
            + w_stabneumann_mod_old
            + w_membrane_old
            + w_robin_valve_old
        )
        self.deltaW_ext_mid = (
            w_neumann_mid
            + w_body_mid
            + w_robin_mid
            + w_stabneumann_mid
            + w_stabneumann_mod_mid
            + w_membrane_mid
            + w_robin_valve_mid
        )

        # stabilization for equal-order velocity-pressure approximation
        if self.stabilization is not None:
            # should only be used for equal-order approximations
            #assert self.order_vel == self.order_pres

            # general residual-based variational multiscale stabilization: specify which terms to include (defaults to full scheme)
            stab_types = self.stabilization.get("types", {"supg": True, "pspg": True, "cross": True, "reysub": True, "lsic": True, "cip": False})
            self.have_supg = stab_types.get("supg", False)
            self.have_pspg = stab_types.get("pspg", False)
            self.have_lsic = stab_types.get("lsic", False)
            self.have_cross = stab_types.get("cross", False)
            self.have_reysub = stab_types.get("reysub", False)
            self.have_cip = stab_types.get("cip", False)

            # reduced stabiliztion scheme optimized for first-order: missing transient NS term as well as divergence stress term of strong residual
            self.scheme_type = self.stabilization.get("scheme_type", {"res_v": "full", "res_p": "full"})
            # how to choose stabilization parameters: spatially constant, or depending on v, dt, eta
            stab_params = self.stabilization.get("stab_params", "const")
            if stab_params=="const":
                vscale = self.stabilization["vscale"]

            self.full_rbvms_coupled = self.stabilization.get("full_rbvms_coupled", False)

            # cell diameter (could also use max edge length self.io.emax0, but seems to yield similar/same results)
            h = self.io.hd0

            self.stab_symm = self.stabilization.get("symmetric", False)

            dscales = self.stabilization.get("dscales", {"supg": 1.0, "pspg": 1.0, "lsic": 1.0, "cross": 1.0, "reysub": 1.0, "cip": 1.0})
            self.scale_supg = dscales.get("supg", 1.0)
            self.scale_pspg = dscales.get("pspg", 1.0)
            self.scale_lsic = dscales.get("lsic", 1.0)
            self.scale_cross = dscales.get("cross", 1.0)
            self.scale_reysub = dscales.get("reysub", 1.0)
            self.scale_cip = dscales.get("cip", 1.0)

            # mask: if True, stabilization is smoothly restricted to bulk fluid in multiphase flow
            self.stab_mask = self.stabilization.get("mask_bulk", {"tau_m": False, "tau_c": False, "eps": 1e-3, "dmin_m": 0.0, "dmin_c": 0.0, "previous_state": False})
            stab_params_previous_state = self.stabilization.get("stab_params_previous_state", False)

            # collect capillary forces for multiphase fluid that enter the strong residual (for stabilization)
            self.f_cap, f_cap_old, f_cap_mid = [], [], []
            for n, M in enumerate(self.domain_ids):
                if self.is_multiphase and self.scheme_type["res_v"] == "full":
                    self.f_cap.append(self.vf.capillary_force(self.phasevar["phi"], self.phasevar["mu"], self.dx(M), F=self.alevar["Fale"], return_type="strong"))
                    f_cap_old.append(self.vf.capillary_force(self.phasevar["phi_old"], self.phasevar["mu_old"], self.dx(M), F=self.alevar["Fale_old"], return_type="strong"))
                    f_cap_mid.append(self.vf.capillary_force(self.phasevar["phi_mid"], self.phasevar["mu_mid"], self.dx(M), F=self.alevar["Fale_mid"], return_type="strong"))
                else:
                    self.f_cap.append(ufl.constantvalue.zero(self.dim))
                    f_cap_old.append(ufl.constantvalue.zero(self.dim))
                    f_cap_mid.append(ufl.constantvalue.zero(self.dim))

            if self.scheme_type["res_v"] == "reduced":
                assert self.order_vel == 1
                assert self.order_pres == 1

            # collect stab parameters, n+1 strong residuals, and n+1 masks in lists, since need for access outside of this loop (e.g., power computations of output)
            self.tau_m, self.tau_m_old, self.tau_m_mid = [None]*self.num_domains, [None]*self.num_domains, [None]*self.num_domains
            self.tau_c, self.tau_c_old, self.tau_c_mid = [None]*self.num_domains, [None]*self.num_domains, [None]*self.num_domains
            self.tau_cip, self.tau_cip_old, self.tau_cip_mid = [None]*self.num_domains, [None]*self.num_domains, [None]*self.num_domains
            self.residual_v_strong, self.residual_v_strong_old, self.residual_v_strong_mid = [None]*self.num_domains, [None]*self.num_domains, [None]*self.num_domains
            self.residual_p_strong, self.residual_p_strong_old, self.residual_p_strong_mid = [None]*self.num_domains, [None]*self.num_domains, [None]*self.num_domains
            self.mskm, self.mskc = [None]*self.num_domains, [None]*self.num_domains

            for n, M in enumerate(self.domain_ids):
                if self.num_dupl == 1:
                    j = 0
                else:
                    j = n

                if stab_params=="const":
                    tau_base = h / vscale

                    self.tau_m[n] = tau_base
                    self.tau_c[n] = h**2.0 / tau_base

                    self.tau_m_old[n], self.tau_m_mid[n] = self.tau_m[n], self.tau_m[n]
                    self.tau_c_old[n], self.tau_c_mid[n] = self.tau_c[n], self.tau_c[n]
                elif stab_params=="dt_vel_visc" or stab_params=="dt_vel":
                    if self.is_ale:
                        v_eff = self.v - self.alevar["w"]
                        v_eff_old = self.v_old - self.alevar["w_old"]
                        v_eff_mid = self.vel_mid - self.alevar["w_mid"]
                    else:
                        v_eff = self.v
                        v_eff_old = self.v_old
                        v_eff_mid = self.vel_mid
                    # directly use squared vel norm since the norm gets squared anyway
                    v_eff_norm_sq = ufl.dot(v_eff, v_eff)
                    v_eff_norm_sq_old = ufl.dot(v_eff_old, v_eff_old)
                    v_eff_norm_sq_mid = ufl.dot(v_eff_mid, v_eff_mid)

                    if stab_params=="dt_vel_visc":
                        if self.is_multiphase:
                            eta_eff = self.ma[n].materials["newtonian"]["eta1"] * (1.0 - self.chi_v) + self.ma[n].materials["newtonian"]["eta2"] * self.chi_v
                            eta_eff_old = self.ma[n].materials["newtonian"]["eta1"] * (1.0 - self.chi_v_old) + self.ma[n].materials["newtonian"]["eta2"] * self.chi_v_old
                            eta_eff_mid = self.ma[n].materials["newtonian"]["eta1"] * (1.0 - self.chi_v_mid) + self.ma[n].materials["newtonian"]["eta2"] * self.chi_v_mid
                        else:
                            eta_eff = self.ma[n].materials["newtonian"]["eta"]
                            eta_eff_old = self.ma[n].materials["newtonian"]["eta"]
                            eta_eff_mid = self.ma[n].materials["newtonian"]["eta"]
                        rho_eff = self.vf.get_density(self.rho[n], chi=self.chi_m)
                        rho_eff_old = self.vf.get_density(self.rho[n], chi=self.chi_m_old)
                        rho_eff_mid = self.vf.get_density(self.rho[n], chi=self.chi_m_mid)

                    cscales = self.stabilization.get("cscales", {"ct": 2.0, "cv": 2.0, "cnu": 4.0})
                    if stab_params=="dt_vel":
                        tau_base = ( (cscales["ct"] / self.dt)**2.0 + (cscales["cv"]**2.0*v_eff_norm_sq / h**2.0) ) ** (-1.0/2.0)
                        tau_base_old = ( (cscales["ct"] / self.dt)**2.0 + (cscales["cv"]**2.0*v_eff_norm_sq_old / h**2.0) ) ** (-1.0/2.0)
                        tau_base_mid = ( (cscales["ct"] / self.dt)**2.0 + (cscales["cv"]**2.0*v_eff_norm_sq_mid / h**2.0) ) ** (-1.0/2.0)
                    elif stab_params=="dt_vel_visc":
                        tau_base = ( (cscales["ct"] / self.dt)**2.0 + (cscales["cv"]**2.0*v_eff_norm_sq / h**2.0) + (cscales["cnu"]*eta_eff / (rho_eff * h**2.0))**2.0 ) ** (-1.0/2.0)
                        tau_base_old = ( (cscales["ct"] / self.dt)**2.0 + (cscales["cv"]**2.0*v_eff_norm_sq_old / h**2.0) + (cscales["cnu"]*eta_eff_old / (rho_eff_old * h**2.0))**2.0 ) ** (-1.0/2.0)
                        tau_base_mid = ( (cscales["ct"] / self.dt)**2.0 + (cscales["cv"]**2.0*v_eff_norm_sq_mid / h**2.0) + (cscales["cnu"]*eta_eff_mid / (rho_eff_mid * h**2.0))**2.0 ) ** (-1.0/2.0)

                    # stabilization parameters can be chosen from a converged (previous) state to reduce degree of nonlinearity (without sacrificing strong residual consistency)
                    if not stab_params_previous_state:
                        self.tau_m[n] = tau_base
                        self.tau_c[n] = h**2.0 / tau_base
                        self.tau_cip[n] = h * tau_base

                        self.tau_m_old[n] = tau_base_old
                        self.tau_c_old[n] = h**2.0 / tau_base_old
                        self.tau_cip_old[n] = h * tau_base_old

                        self.tau_m_mid[n] = tau_base_mid
                        self.tau_c_mid[n] = h**2.0 / tau_base_mid
                        self.tau_cip_mid[n] = h * tau_base_mid
                    else:
                        self.tau_m[n] = tau_base_old
                        self.tau_c[n] = h**2.0 / tau_base_old
                        self.tau_cip[n] = h * tau_base_old

                        self.tau_m_old[n] = tau_base_old
                        self.tau_c_old[n] = h**2.0 / tau_base_old
                        self.tau_cip_old[n] = h * tau_base_old

                        self.tau_m_mid[n] = tau_base_old
                        self.tau_c_mid[n] = h**2.0 / tau_base_old
                        self.tau_cip_mid[n] = h * tau_base_old
                else:
                    raise ValueError("Unknown value for 'stab_params'. Choose either 'const', 'dt_vel', or 'dt_vel_visc'.")

                if self.phasevar["chi"] is not None:
                    dmin_m = self.stab_mask.get("dmin_m", 0.0)
                    dmin_c = self.stab_mask.get("dmin_c", 0.0)
                    eps_msk = self.stab_mask.get("eps", 1e-3)
                    use_prev_state = self.stab_mask.get("previous_state", False)
                    # mask that is mostly zero within chi [0,1] and smoothly transits to 1 over eps at interface bounds
                    self.mskm[n] = self.chi_mask(self.phasevar["chiU"], eps_msk, dmin_m)
                    mskm_old = self.chi_mask(self.phasevar["chiU_old"], eps_msk, dmin_m)
                    mskm_mid = self.chi_mask(self.phasevar["chiU_mid"], eps_msk, dmin_m)
                    self.mskc[n] = self.chi_mask(self.phasevar["chiU"], eps_msk, dmin_c)
                    mskc_old = self.chi_mask(self.phasevar["chiU_old"], eps_msk, dmin_c)
                    mskc_mid = self.chi_mask(self.phasevar["chiU_mid"], eps_msk, dmin_c)

                    if self.stab_mask["tau_m"]:
                        # to decrease degree of nonlinearity, we might want the previous converged step state as a mask
                        if use_prev_state:
                            self.tau_m[n] *= mskm_old
                            self.tau_m_old[n] *= mskm_old
                            self.tau_m_mid[n] *= mskm_old
                        else:
                            self.tau_m[n] *= self.mskm[n]
                            self.tau_m_old[n] *= mskm_old
                            self.tau_m_mid[n] *= mskm_mid
                    if self.stab_mask["tau_c"]:
                        # to decrease degree of nonlinearity, we might want the previous converged step state as a mask
                        if use_prev_state:
                            self.tau_c[n] *= mskc_old
                            self.tau_c_old[n] *= mskc_old
                            self.tau_c_mid[n] *= mskc_old
                        else:
                            self.tau_c[n] *= self.mskc[n]
                            self.tau_c_old[n] *= mskc_old
                            self.tau_c_mid[n] *= mskc_mid

                # strong momentum residuals
                if self.fluid_governing_type == "navierstokes_transient":
                    if self.scheme_type["res_v"] == "full" or self.scheme_type["res_v"] == "full_bulk":
                        self.residual_v_strong[n] = self.vf.res_v_strong_navierstokes_transient(
                            self.accmom[n],
                            self.v,
                            self.rho[n],
                            self.Jrhodot_m[n],
                            self.ma[n].sigma(
                                self.v,
                                self.p_[j],
                                F=self.alevar["Fale"],
                                chi=self.chi_v,
                            ),
                            self.f_body[n]-self.f_cap[n],
                            w=self.alevar["w"],
                            F=self.alevar["Fale"],
                            chi=self.chi_m,
                        )
                        self.residual_v_strong_old[n] = self.vf.res_v_strong_navierstokes_transient(
                            self.amom_old[n],
                            self.v_old,
                            self.rho[n],
                            self.Jrhodot_m_old[n],
                            self.ma[n].sigma(
                                self.v_old,
                                self.p_old_[j],
                                F=self.alevar["Fale_old"],
                                chi=self.chi_v_old,
                            ),
                            f_body_old[n]-f_cap_old[n],
                            w=self.alevar["w_old"],
                            F=self.alevar["Fale_old"],
                            chi=self.chi_m_old,
                        )
                        self.residual_v_strong_mid[n] = self.vf.res_v_strong_navierstokes_transient(
                            self.accmom_mid[n],
                            self.vel_mid,
                            self.rho[n],
                            self.Jrhodot_m_mid[n],
                            self.ma[n].sigma(
                                self.vel_mid,
                                self.pf_mid_[j],
                                F=self.alevar["Fale_mid"],
                                chi=self.chi_v_mid,
                            ),
                            f_body_mid[n]-f_cap_mid[n],
                            w=self.alevar["w_mid"],
                            F=self.alevar["Fale_mid"],
                            chi=self.chi_m_mid,
                        )
                    elif self.scheme_type["res_v"] == "reduced":  # no viscous stress term and no dv/dt term
                        self.residual_v_strong[n] = self.vf.f_inert_strong_navierstokes_steady(
                            self.v,
                            self.rho[n],
                            F=self.alevar["Fale"],
                            chi=self.chi_m,
                        ) + self.vf.f_gradp_strong(self.p_[j], F=self.alevar["Fale"]) - self.f_body[n] + self.f_cap[n]
                        self.residual_v_strong_old[n] = self.vf.f_inert_strong_navierstokes_steady(
                            self.v_old,
                            self.rho[n],
                            F=self.alevar["Fale_old"],
                            chi=self.chi_m_old,
                        ) + self.vf.f_gradp_strong(self.p_old_[j], F=self.alevar["Fale_old"]) - f_body_old[n] + f_cap_old[n]
                        self.residual_v_strong_mid[n] = self.vf.f_inert_strong_navierstokes_steady(
                            self.vel_mid,
                            self.rho[n],
                            w=self.alevar["w_mid"],
                            F=self.alevar["Fale_mid"],
                            chi=self.chi_m_mid,
                        ) + self.vf.f_gradp_strong(self.pf_mid_[j], F=self.alevar["Fale_mid"]) - f_body_mid[n] + f_cap_mid[n]
                    else:
                        raise ValueError("Unknown scheme type for momentum residual. Choose 'full' or 'reduced'.")
                elif self.fluid_governing_type == "navierstokes_steady":
                    if self.scheme_type["res_v"] == "full" or self.scheme_type["res_v"] == "full_bulk":
                        self.residual_v_strong[n] = self.vf.res_v_strong_navierstokes_steady(
                            self.v,
                            self.rho[n],
                            self.ma[n].sigma(
                                self.v,
                                self.p_[j],
                                F=self.alevar["Fale"],
                                chi=self.chi_v,
                            ),
                            self.f_body[n]-self.f_cap[n],
                            w=self.alevar["w"],
                            F=self.alevar["Fale"],
                            chi=self.chi_m,
                        )
                        self.residual_v_strong_old[n] = self.vf.res_v_strong_navierstokes_steady(
                            self.v_old,
                            self.rho[n],
                            self.ma[n].sigma(
                                self.v_old,
                                self.p_old_[j],
                                F=self.alevar["Fale_old"],
                                chi=self.chi_v_old,
                            ),
                            f_body_old[n]-f_cap_old[n],
                            w=self.alevar["w_old"],
                            F=self.alevar["Fale_old"],
                            chi=self.chi_m_old,
                        )
                        self.residual_v_strong_mid[n] = self.vf.res_v_strong_navierstokes_steady(
                            self.vel_mid,
                            self.rho[n],
                            self.ma[n].sigma(
                                self.vel_mid,
                                self.pf_mid_[j],
                                F=self.alevar["Fale_mid"],
                                chi=self.chi_v_mid,
                            ),
                            f_body_mid[n]-f_cap_mid[n],
                            w=self.alevar["w_mid"],
                            F=self.alevar["Fale_mid"],
                            chi=self.chi_m_mid,
                        )
                    elif self.scheme_type["res_v"] == "reduced":  # no viscous stress term
                        self.residual_v_strong[n] = self.vf.f_inert_strong_navierstokes_steady(
                            self.v,
                            self.rho[n],
                            w=self.alevar["w"],
                            F=self.alevar["Fale"],
                            chi=self.chi_m,
                        ) + self.vf.f_gradp_strong(self.p_[j], F=self.alevar["Fale"]) - self.f_body[n] + self.f_cap[n]
                        self.residual_v_strong_old[n] = self.vf.f_inert_strong_navierstokes_steady(
                            self.v_old,
                            self.rho[n],
                            w=self.alevar["w_old"],
                            F=self.alevar["Fale_old"],
                            chi=self.chi_m_old,
                        ) + self.vf.f_gradp_strong(self.p_old_[j], F=self.alevar["Fale_old"]) - f_body_old[n] + f_cap_old[n]
                        self.residual_v_strong_mid[n] = self.vf.f_inert_strong_navierstokes_steady(
                            self.vel_mid,
                            self.rho[n],
                            w=self.alevar["w_mid"],
                            F=self.alevar["Fale_mid"],
                            chi=self.chi_m_mid,
                        ) + self.vf.f_gradp_strong(self.pf_mid_[j], F=self.alevar["Fale_mid"]) - f_body_mid[n] + f_cap_mid[n]
                    else:
                        raise ValueError("Unknown scheme type for momentum residual. Choose 'full' or 'reduced'.")
                elif self.fluid_governing_type == "stokes_transient":
                    if self.scheme_type["res_v"] == "full" or self.scheme_type["res_v"] == "full_bulk":
                        self.residual_v_strong[n] = self.vf.res_v_strong_stokes_transient(
                            self.accmom[n],
                            self.v,
                            self.rho[n],
                            self.ma[n].sigma(
                                self.v,
                                self.p_[j],
                                F=self.alevar["Fale"],
                                chi=self.chi_v,
                            ),
                            self.f_body[n]-self.f_cap[n],
                            w=self.alevar["w"],
                            F=self.alevar["Fale"],
                            chi=self.chi_m,
                        )
                        self.residual_v_strong_old[n] = self.vf.res_v_strong_stokes_transient(
                            self.amom_old[n],
                            self.v_old,
                            self.rho[n],
                            self.ma[n].sigma(
                                self.v_old,
                                self.p_old_[j],
                                F=self.alevar["Fale_old"],
                                chi=self.chi_v_old,
                            ),
                            f_body_old[n]-f_cap_old[n],
                            w=self.alevar["w_old"],
                            F=self.alevar["Fale_old"],
                            chi=self.chi_m_old,
                        )
                        self.residual_v_strong_mid[n] = self.vf.res_v_strong_stokes_transient(
                            self.accmom_mid[n],
                            self.vel_mid,
                            self.rho[n],
                            self.ma[n].sigma(
                                self.vel_mid,
                                self.pf_mid_[j],
                                F=self.alevar["Fale_mid"],
                                chi=self.chi_v_mid,
                            ),
                            f_body_mid[n]-f_cap_mid[n],
                            w=self.alevar["w_mid"],
                            F=self.alevar["Fale_mid"],
                            chi=self.chi_m_mid,
                        )
                    elif self.scheme_type["res_v"] == "reduced":  # no viscous stress term
                        self.residual_v_strong[n] = self.vf.f_inert_strong_stokes_transient(
                            self.accmom[n],
                            self.v,
                            self.rho[n],
                            w=self.alevar["w"],
                            F=self.alevar["Fale"],
                            chi=self.chi_m,
                        ) + self.vf.f_gradp_strong(self.p_[j], F=self.alevar["Fale"]) - self.f_body[n] + self.f_cap[n]
                        self.residual_v_strong_old[n] = self.vf.f_inert_strong_stokes_transient(
                            self.amom_old[n],
                            self.v_old,
                            self.rho[n],
                            w=self.alevar["w_old"],
                            F=self.alevar["Fale_old"],
                            chi=self.chi_m_old,
                        ) + self.vf.f_gradp_strong(self.p_old_[j], F=self.alevar["Fale_old"]) - f_body_old[n] + f_cap_old[n]
                        self.residual_v_strong_mid[n] = self.vf.f_inert_strong_stokes_transient(
                            self.accmom_mid[n],
                            self.vel_mid,
                            self.rho[n],
                            w=self.alevar["w_mid"],
                            F=self.alevar["Fale_mid"],
                            chi=self.chi_m_mid,
                        ) + self.vf.f_gradp_strong(self.pf_mid_[j], F=self.alevar["Fale_mid"]) - f_body_mid[n] + f_cap_mid[n]
                    else:
                        raise ValueError("Unknown scheme type for momentum residual. Choose 'full' or 'reduced'.")
                elif self.fluid_governing_type == "stokes_steady":
                    if self.scheme_type["res_v"] == "full" or self.scheme_type["res_v"] == "full_bulk":
                        self.residual_v_strong[n] = self.vf.res_v_strong_stokes_steady(
                            self.rho[n],
                            self.ma[n].sigma(
                                self.v,
                                self.p_[j],
                                F=self.alevar["Fale"],
                                chi=self.chi_v,
                            ),
                            self.f_body[n]-self.f_cap[n],
                            F=self.alevar["Fale"],
                        )
                        self.residual_v_strong_old[n] = self.vf.res_v_strong_stokes_steady(
                            self.rho[n],
                            self.ma[n].sigma(
                                self.v_old,
                                self.p_old_[j],
                                F=self.alevar["Fale_old"],
                                chi=self.chi_v_old,
                            ),
                            f_body_old[n]-f_cap_old[n],
                            F=self.alevar["Fale_old"],
                        )
                        self.residual_v_strong_mid[n] = self.vf.res_v_strong_stokes_steady(
                            self.rho[n],
                            self.ma[n].sigma(
                                self.vel_mid,
                                self.pf_mid_[j],
                                F=self.alevar["Fale_mid"],
                                chi=self.chi_v_mid,
                            ),
                            f_body_mid[n]-f_cap_mid[n],
                            F=self.alevar["Fale_mid"],
                        )
                    elif self.scheme_type["res_v"] == "reduced":  # no viscous stress term
                        self.residual_v_strong[n] = self.vf.f_gradp_strong(self.p_[j], F=self.alevar["Fale"]) - self.f_body[n] + self.f_cap[n]
                        self.residual_v_strong_old[n] = self.vf.f_gradp_strong(self.p_old_[j], F=self.alevar["Fale_old"]) - f_body_old[n] + f_cap_old[n]
                        self.residual_v_strong_mid[n] = self.vf.f_gradp_strong(self.pf_mid_[j], F=self.alevar["Fale_mid"]) - f_body_mid[n] + f_cap_mid[n]
                    else:
                        raise ValueError("Unknown scheme type for momentum residual. Choose 'full' or 'reduced'.")
                else:
                    raise ValueError("Unknown fluid_governing_type!")

                # strong continuity residuals
                self.residual_p_strong[n] = self.vf.res_p_strong(
                    self.v,
                    self.rho[n],
                    w=self.alevar["w"],
                    F=self.alevar["Fale"],
                    chi=self.chi_c,
                    rhodot=self.Jrhodot_c[n],
                )
                self.residual_p_strong_old[n] = self.vf.res_p_strong(
                    self.v_old,
                    self.rho[n],
                    w=self.alevar["w_old"],
                    F=self.alevar["Fale_old"],
                    chi=self.chi_c_old,
                    rhodot=self.Jrhodot_c_old[n],
                )
                self.residual_p_strong_mid[n] = self.vf.res_p_strong(
                    self.vel_mid,
                    self.rho[n],
                    w=self.alevar["w_mid"],
                    F=self.alevar["Fale_mid"],
                    chi=self.chi_c_mid,
                    rhodot=self.Jrhodot_c_mid[n],
                )

                # SUPG (streamline-upwind Petrov-Galerkin) for Navier-Stokes
                if (
                    self.fluid_governing_type == "navierstokes_transient"
                    or self.fluid_governing_type == "navierstokes_steady"
                ):
                    if self.have_supg:
                        self.deltaW_int += self.vf.stab_supg(
                            self.scale_supg,
                            self.v,
                            self.var_v,
                            self.residual_v_strong[n],
                            self.tau_m[n],
                            self.dx(M),
                            w=self.alevar["w"],
                            F=self.alevar["Fale"],
                            symmetric=self.stab_symm,
                        )
                        self.deltaW_int_old += self.vf.stab_supg(
                            self.scale_supg,
                            self.v_old,
                            self.var_v,
                            self.residual_v_strong_old[n],
                            self.tau_m_old[n],
                            self.dx(M),
                            w=self.alevar["w_old"],
                            F=self.alevar["Fale_old"],
                            symmetric=self.stab_symm,
                        )
                        self.deltaW_int_mid += self.vf.stab_supg(
                            self.scale_supg,
                            self.vel_mid,
                            self.var_v,
                            self.residual_v_strong_mid[n],
                            self.tau_m_mid[n],
                            self.dx(M),
                            w=self.alevar["w_mid"],
                            F=self.alevar["Fale_mid"],
                            symmetric=self.stab_symm,
                        )

                    if self.have_cross:
                        # cross-stress
                        self.deltaW_int += self.vf.stab_cross(
                            self.scale_cross,
                            self.v,
                            self.var_v,
                            self.residual_v_strong[n],
                            self.tau_m[n],
                            self.dx(M),
                            w=self.alevar["w"],
                            F=self.alevar["Fale"],
                            chi=self.chi_m,
                        )
                        self.deltaW_int_old += self.vf.stab_cross(
                            self.scale_cross,
                            self.v_old,
                            self.var_v,
                            self.residual_v_strong_old[n],
                            self.tau_m_old[n],
                            self.dx(M),
                            w=self.alevar["w_old"],
                            F=self.alevar["Fale_old"],
                            chi=self.chi_m_old,
                        )
                        self.deltaW_int_mid += self.vf.stab_cross(
                            self.scale_cross,
                            self.vel_mid,
                            self.var_v,
                            self.residual_v_strong_mid[n],
                            self.tau_m_mid[n],
                            self.dx(M),
                            w=self.alevar["w_mid"],
                            F=self.alevar["Fale_mid"],
                            chi=self.chi_m_mid,
                        )
                    if self.have_reysub:
                        # Reynolds subgrid stress
                        self.deltaW_int += self.vf.stab_reysub(
                            self.scale_reysub,
                            self.rho[n],
                            self.var_v,
                            self.residual_v_strong[n],
                            self.tau_m[n],
                            self.dx(M),
                            w=self.alevar["w"],
                            F=self.alevar["Fale"],
                            chi=self.chi_m,
                        )
                        self.deltaW_int_old += self.vf.stab_reysub(
                            self.scale_reysub,
                            self.rho[n],
                            self.var_v,
                            self.residual_v_strong_old[n],
                            self.tau_m_old[n],
                            self.dx(M),
                            w=self.alevar["w_old"],
                            F=self.alevar["Fale_old"],
                            chi=self.chi_m_old,
                        )
                        self.deltaW_int_mid += self.vf.stab_reysub(
                            self.scale_reysub,
                            self.rho[n],
                            self.var_v,
                            self.residual_v_strong_mid[n],
                            self.tau_m_mid[n],
                            self.dx(M),
                            w=self.alevar["w_mid"],
                            F=self.alevar["Fale_mid"],
                            chi=self.chi_m_mid,
                        )
                if self.have_lsic:
                    # LSIC (least-squares on incompressibility constraint) for Navier-Stokes and Stokes
                    self.deltaW_int += self.vf.stab_lsic(
                        self.scale_lsic,
                        self.var_v,
                        self.residual_p_strong[n],
                        self.tau_c[n],
                        self.rho[n],
                        self.dx(M),
                        F=self.alevar["Fale"],
                        chi=self.phasevar["chi"],
                        rp=self.scheme_type["res_p"],
                    )
                    self.deltaW_int_old += self.vf.stab_lsic(
                        self.scale_lsic,
                        self.var_v,
                        self.residual_p_strong_old[n],
                        self.tau_c_old[n],
                        self.rho[n],
                        self.dx(M),
                        F=self.alevar["Fale_old"],
                        chi=self.phasevar["chi_old"],
                        rp=self.scheme_type["res_p"],
                    )
                    self.deltaW_int_mid += self.vf.stab_lsic(
                        self.scale_lsic,
                        self.var_v,
                        self.residual_p_strong_mid[n],
                        self.tau_c_mid[n],
                        self.rho[n],
                        self.dx(M),
                        F=self.alevar["Fale_mid"],
                        chi=self.phasevar["chi_mid"],
                        rp=self.scheme_type["res_p"],
                    )
                if self.have_pspg:
                    # PSPG (pressure-stabilizing Petrov-Galerkin) for Navier-Stokes and Stokes
                    self.deltaW_p[n] += self.vf.stab_pspg(
                        self.scale_pspg,
                        self.var_p_[j],
                        self.residual_v_strong[n],
                        self.tau_m[n],
                        self.rho[n],
                        self.dx_p[j](M),
                        F=self.alevar["Fale"],
                        chi=self.phasevar["chi"],
                        rp=self.scheme_type["res_p"],
                    )
                    self.deltaW_p_old[n] += self.vf.stab_pspg(
                        self.scale_pspg,
                        self.var_p_[j],
                        self.residual_v_strong_old[n],
                        self.tau_m_old[n],
                        self.rho[n],
                        self.dx_p[j](M),
                        F=self.alevar["Fale_old"],
                        chi=self.phasevar["chi_old"],
                        rp=self.scheme_type["res_p"],
                    )
                    self.deltaW_p_mid[n] += self.vf.stab_pspg(
                        self.scale_pspg,
                        self.var_p_[j],
                        self.residual_v_strong_mid[n],
                        self.tau_m_mid[n],
                        self.rho[n],
                        self.dx_p[j](M),
                        F=self.alevar["Fale_mid"],
                        chi=self.phasevar["chi_mid"],
                        rp=self.scheme_type["res_p"],
                    )

                if self.have_cip:
                    # Continuous Interior Penalty method for pressure
                    self.deltaW_p[n] += self.vf.stab_cip(
                        self.scale_cip,
                        self.tau_cip[n],
                        self.rho[n],
                        self.p_[j],
                        self.var_p_[j],
                        self.bmeasures[-1],
                        F=self.alevar["Fale"],
                        chi=self.phasevar["chi"],
                    )
                    # Continuous Interior Penalty method for pressure
                    self.deltaW_p_old[n] += self.vf.stab_cip(
                        self.scale_cip,
                        self.tau_cip_old[n],
                        self.rho[n],
                        self.p_old_[j],
                        self.var_p_[j],
                        self.bmeasures[-1],
                        F=self.alevar["Fale_old"],
                        chi=self.phasevar["chi_old"],
                    )
                    # Continuous Interior Penalty method for pressure
                    self.deltaW_p_mid[n] += self.vf.stab_cip(
                        self.scale_cip,
                        self.tau_cip_mid[n],
                        self.rho[n],
                        self.pf_mid_[j],
                        self.var_p_[j],
                        self.bmeasures[-1],
                        F=self.alevar["Fale_mid"],
                        chi=self.phasevar["chi_mid"],
                    )

                # now take care of stabilization for the prestress problem (only FrSI)
                if self.prestress_initial or self.prestress_initial_only:
                    residual_p_strong_prestr = self.vf.res_p_strong(
                        self.v,
                        self.rho[n],
                        w=self.alevar["w"],
                        F=self.alevar["Fale"],
                        chi=self.chi_c,
                        rhodot=self.Jrhodot_c[n],
                    )
                    if self.have_lsic:
                        # LSIC term
                        self.deltaW_prestr_int += self.vf.stab_lsic(
                            self.scale_lsic,
                            self.var_v,
                            residual_p_strong_prestr,
                            self.tau_c[n],
                            self.rho[n],
                            self.dx(M),
                            F=self.alevar["Fale"],
                            chi=self.phasevar["chi"],
                            rp=self.scheme_type["res_p"],
                        )
                    # get the respective strong residual depending on the prestress kinetic type...
                    if self.prestress_kinetic == "navierstokes_transient":
                        if not self.reduced_stab:
                            residual_v_strong_prestr = self.vf.res_v_strong_navierstokes_transient(
                                self.acc_prestr,
                                self.v,
                                self.rho[n],
                                self.Jrhodot_m[n],
                                self.ma[n].sigma(
                                    self.v,
                                    self.p_[j],
                                    F=self.alevar["Fale"],
                                    chi=self.chi_v,
                                ),
                                w=self.alevar["w"],
                                F=self.alevar["Fale"],
                                chi=self.chi_m,
                            )
                        else:  # no viscous stress term and no dv/dt term
                            residual_v_strong_prestr = self.vf.f_inert_strong_navierstokes_steady(
                                self.v,
                                self.rho[n],
                                F=self.alevar["Fale"],
                                chi=self.chi_m,
                            ) + self.vf.f_gradp_strong(self.p_[j], F=self.alevar["Fale"])
                    elif self.prestress_kinetic == "navierstokes_steady":
                        if not self.reduced_stab:
                            residual_v_strong_prestr = self.vf.res_v_strong_navierstokes_steady(
                                self.v,
                                self.rho[n],
                                self.ma[n].sigma(
                                    self.v,
                                    self.p_[j],
                                    F=self.alevar["Fale"],
                                    chi=self.chi_v,
                                ),
                                w=self.alevar["w"],
                                F=self.alevar["Fale"],
                                chi=self.chi_m,
                            )
                        else:  # no viscous stress term
                            residual_v_strong_prestr = self.vf.f_inert_strong_navierstokes_steady(
                                self.v,
                                self.rho[n],
                                F=self.alevar["Fale"],
                                chi=self.chi_m,
                            ) + self.vf.f_gradp_strong(self.p_[j], F=self.alevar["Fale"])
                    elif self.prestress_kinetic == "stokes_transient":
                        if not self.reduced_stab:
                            residual_v_strong_prestr = self.vf.res_v_strong_stokes_transient(
                                self.acc_prestr,
                                self.v,
                                self.rho[n],
                                self.ma[n].sigma(
                                    self.v,
                                    self.p_[j],
                                    F=self.alevar["Fale"],
                                    chi=self.chi_v,
                                ),
                                w=self.alevar["w"],
                                F=self.alevar["Fale"],
                                chi=self.chi_m,
                            )
                        else:  # no viscous stress term
                            residual_v_strong_prestr = self.vf.f_inert_strong_stokes_transient(
                                self.acc_prestr,
                                self.v,
                                self.rho[n],
                                w=self.alevar["w"],
                                F=self.alevar["Fale"],
                                chi=self.chi_m,
                            ) + self.vf.f_gradp_strong(self.p_[j], F=self.alevar["Fale"])
                    elif self.prestress_kinetic == "none":
                        if not self.reduced_stab:
                            residual_v_strong_prestr = self.vf.res_v_strong_stokes_steady(
                                self.rho[n],
                                self.ma[n].sigma(
                                    self.v,
                                    self.p_[j],
                                    F=self.alevar["Fale"],
                                    chi=self.chi_v,
                                ),
                                F=self.alevar["Fale"],
                            )
                        else:  # no viscous stress term
                            residual_v_strong_prestr = self.vf.f_gradp_strong(self.p_[j], F=self.alevar["Fale"])
                    else:
                        raise ValueError("Unknown prestress_kinetic option!")
                    if self.have_pspg:
                        # PSPG term
                        self.deltaW_p_prestr[n] += self.vf.stab_pspg(
                            self.scale_pspg,
                            self.var_p_[j],
                            residual_v_strong_prestr,
                            self.tau_m[n],
                            self.rho[n],
                            self.dx(M),
                            F=self.alevar["Fale"],
                            chi=self.phasevar["chi"],
                            rp=self.scheme_type["res_p"],
                        )
                    if self.have_supg:
                    # SUPG term only for kinetic prestress...
                        if (
                            self.prestress_kinetic == "navierstokes_transient"
                            or self.prestress_kinetic == "navierstokes_steady"
                        ):
                            self.deltaW_prestr_int += self.vf.stab_supg(
                                self.scale_supg,
                                self.v,
                                self.var_v,
                                residual_v_strong_prestr,
                                self.tau_m[n],
                                self.dx(M),
                                w=self.alevar["w"],
                                F=self.alevar["Fale"],
                                symmetric=self.stab_symm,
                            )

        ### full weakforms

        # kinetic plus internal minus external virtual power
        # evaluate nonlinear terms trapezoidal-like: a * f(u_{n+1}) + (1-a) * f(u_{n})
        if self.ti.res_eval == "trap":
            self.weakform_v = (
                self.timefac_m * self.deltaW_kin
                + (1.0 - self.timefac_m) * self.deltaW_kin_old
                + self.timefac * self.deltaW_int
                + (1.0 - self.timefac) * self.deltaW_int_old
                - self.timefac * self.deltaW_ext
                - (1.0 - self.timefac) * self.deltaW_ext_old
            )
        # evaluate nonlinear terms midpoint-like: f(a*u_{n+1} + (1-a)*u_{n})
        if self.ti.res_eval == "midp":
            self.weakform_v = self.deltaW_kin_mid + self.deltaW_int_mid - self.deltaW_ext_mid
        # backward scheme (e.g. BDF2 or OST with theta=1)
        if self.ti.res_eval == "back":
            self.weakform_v = self.deltaW_kin + self.deltaW_int - self.deltaW_ext

        (
            self.weakform_p,
            self.weakform_lin_vp,
            self.weakform_lin_pv,
            self.weakform_lin_pp,
        ) = [], [], [], []

        for n in range(self.num_domains):
            if not self.ti.continuity_at_midpoint:
                self.weakform_p.append(self.deltaW_p[n])
            else:
                if self.ti.res_eval == "trap":
                    self.weakform_p.append(self.timefac * self.deltaW_p[n] + (1.0 - self.timefac) * self.deltaW_p_old[n])
                if self.ti.res_eval == "midp":
                    self.weakform_p.append(self.deltaW_p_mid[n])
                if self.ti.res_eval == "back":
                    self.weakform_p.append(self.deltaW_p[n])

        if any(self.mem_active_stress):
            # active stress for reduced solid (FrSI)
            self.tau_a_, na = [], 0
            for nm in range(len(self.bc_dict["membrane"])):
                if self.mem_active_stress[nm]:
                    if self.mem_active_stress_type[nm] == "ode":
                        self.tau_a_.append(self.actstress[na].tau_act(self.tau_a_old, self.dt))
                        na += 1
                    if self.mem_active_stress_type[nm] == "prescribed":
                        self.tau_a_.append(self.act_curve[nm])  # act_curve now stores the prescribed active stress
                else:
                    self.tau_a_.append(ufl.as_ufl(0))

        if self.prestress_initial or self.prestress_initial_only:
            # prestressing weak forms
            self.weakform_prestress_p = []
            self.weakform_prestress_v = self.deltaW_prestr_kin + self.deltaW_prestr_int - self.deltaW_prestr_ext
            for n in range(self.num_domains):
                self.weakform_prestress_p.append(self.deltaW_p_prestr[n])

    def set_variational_forms_jacobian(self):
        self.weakform_lin_vv = ufl.derivative(self.weakform_v, self.v, self.dv)
        for j in range(self.num_dupl):
            self.weakform_lin_vp.append(ufl.derivative(self.weakform_v, self.p_[j], self.dp_[j]))
        for n in range(self.num_domains):
            self.weakform_lin_pv.append(ufl.derivative(self.weakform_p[n], self.v, self.dv))
            if self.num_dupl == 1:
                j = 0
            else:
                j = n
            self.weakform_lin_pp.append(ufl.derivative(self.weakform_p[n], self.p_[j], self.dp_[j]))

        if self.prestress_initial or self.prestress_initial_only:
            # prestressing weak forms
            (
                self.weakform_lin_prestress_vp,
                self.weakform_lin_prestress_pv,
                self.weakform_lin_prestress_pp,
            ) = [], [], []
            self.weakform_lin_prestress_vv = ufl.derivative(self.weakform_prestress_v, self.v, self.dv)
            for j in range(self.num_dupl):
                self.weakform_lin_prestress_vp.append(
                    ufl.derivative(self.weakform_prestress_v, self.p_[j], self.dp_[j])
                )
            for n in range(self.num_domains):
                self.weakform_lin_prestress_pv.append(ufl.derivative(self.weakform_prestress_p[n], self.v, self.dv))
                if self.num_dupl == 1:
                    j = 0
                else:
                    j = n
                self.weakform_lin_prestress_pp.append(
                    ufl.derivative(
                        self.weakform_prestress_p[n],
                        self.p_[j],
                        self.dp_[j],
                    )
                )

    # active stress projection - for reduced solid model
    def evaluate_active_stress(self):
        # project and interpolate to quadrature function space
        tau_a_proj = project(
            self.tau_a_,
            self.Vd_scalar,
            self.dx,
            domids=self.domain_ids,
            comm=self.comm,
            entity_maps=self.io.entity_maps,
        )  # TODO: Should be self.ds here, but yields error; why?
        self.tau_a.x.petsc_vec.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
        self.tau_a.interpolate(tau_a_proj)

    # computes the fluid's total internal power
    def compute_internal_power(self, N, t):
        if self.is_ale:
            J = ufl.det(self.alevar["Fale"])
        else:
            J = 1.0
        ip_all = ufl.as_ufl(0)
        for n, M in enumerate(self.domain_ids):
            if self.num_dupl == 1:
                j = 0
            else:
                j = n
            ip_all += J * ufl.inner(
                self.ma[n].sigma(self.v, self.p_[j], F=self.alevar["Fale"], chi=self.phasevar["chi"]),
                self.ki.shearrate(self.v, F=self.alevar["Fale"]),
            ) * self.dx(M)

        ip = fem.assemble_scalar(fem.form(ip_all, entity_maps=self.io.entity_maps))
        ip = self.comm.allgather(ip)
        internal_power = sum(ip)

        self.io_field.write_output_timeseries(N, t, "fluid_internal_power", internal_power)

    # computes the fluid's total kinetic power
    def compute_kinetic_power(self, N, t):
        kp_all = ufl.as_ufl(0)
        for n, M in enumerate(self.domain_ids):
            if self.fluid_governing_type == "navierstokes_transient":
                kp_all += ufl.dot(self.vf.f_inert_strong_navierstokes_transient(
                    self.accmom[n],
                    self.v,
                    self.rho[n],
                    self.Jrhodot_m[n],
                    w=self.alevar["w"],
                    F=self.alevar["Fale"],
                    chi=self.chi_m,
                ), self.v) * self.dx(M)
            elif self.fluid_governing_type == "navierstokes_steady":
                kp_all += ufl.dot(self.vf.f_inert_strong_navierstokes_steady(
                    self.v,
                    self.rho[n],
                    F=self.alevar["Fale"],
                    chi=self.chi_m,
                ), self.v) * self.dx(M)
            elif self.fluid_governing_type == "stokes_transient":
                kp_all += ufl.dot(self.vf.f_inert_strong_stokes_transient(
                    self.accmom[n],
                    self.v,
                    self.rho[n],
                    w=self.alevar["w"],
                    F=self.alevar["Fale"],
                    chi=self.chi_m,
                ), self.v) * self.dx(M)
            elif self.fluid_governing_type == "stokes_steady":
                pass  # no kinetic term to add for steady Stokes flow
            else:
                raise ValueError("Unknown fluid_governing_type!")

        kp = fem.assemble_scalar(fem.form(kp_all, entity_maps=self.io.entity_maps))
        kp = self.comm.allgather(kp)
        kinetic_power = sum(kp)

        self.io_field.write_output_timeseries(N, t, "fluid_kinetic_power", kinetic_power)

    # computes the fluid's total power from bodyforces
    def compute_power_bodyforce(self, N, t):
        bp_all = ufl.as_ufl(0)
        for n, M in enumerate(self.domain_ids):
            bp_all += ufl.dot(self.f_body[n], self.v) * self.dx(M)

        bp = fem.assemble_scalar(fem.form(bp_all, entity_maps=self.io.entity_maps))
        bp = self.comm.allgather(bp)
        power_bodyforce = sum(bp)

        self.io_field.write_output_timeseries(N, t, "fluid_power_bodyforce", power_bodyforce)

    def compute_mass_conservation(self, N, t):
        mass_form = ufl.as_ufl(0)
        if self.is_ale:
            J, J_old = ufl.det(self.alevar["Fale"]), ufl.det(self.alevar["Fale_old"])
        else:
            J, J_old = 1.0, 1.0
        for n, M in enumerate(self.domain_ids):
            rho_ = self.vf.get_density(self.rho[n], chi=self.phasevar["chiU"])
            rho_old_ = self.vf.get_density(self.rho[n], chi=self.phasevar["chiU_old"])
            mass_form += (J * rho_ - J_old * rho_old_) / (self.dt) * self.dx(M)

        mst = fem.assemble_scalar(fem.form(mass_form, entity_maps=self.io.entity_maps))
        mst = self.comm.allgather(mst)
        self.mass_total = abs(sum(mst))

        utilities.print_status("Total fluid mass change: %.4e" % (self.mass_total), self.comm)

    def compute_energy_dissipation(self, N, t):
        if self.is_ale:
            J = ufl.det(self.alevar["Fale"])
        else:
            J = 1.0
        diss_all = ufl.as_ufl(0)
        for n, M in enumerate(self.domain_ids):
            diss_all += J * ufl.inner(
                self.ma[n].sigma_visc(self.v, F=self.alevar["Fale"], chi=self.phasevar["chi"]),
                self.ki.shearrate(self.v, F=self.alevar["Fale"]),
            ) * self.dx(M)

        diss = fem.assemble_scalar(fem.form(diss_all, entity_maps=self.io.entity_maps))
        diss = self.comm.allgather(diss)
        dissipation = sum(diss)

        self.io_field.write_output_timeseries(N, t, "fluid_dissipation", dissipation)

    def compute_kinetic_energy(self, N, t):
        if self.is_ale:
            J = ufl.det(self.alevar["Fale"])
        else:
            J = 1.0
        e_kin_all = ufl.as_ufl(0)
        for n, M in enumerate(self.domain_ids):
            rho_ = self.vf.get_density(self.rho[n], chi=self.phasevar["chi"])
            e_kin_all += 0.5 * J * rho_ * ufl.dot(self.v, self.v) * self.dx(M)

        e_kin = fem.assemble_scalar(fem.form(e_kin_all, entity_maps=self.io.entity_maps))
        e_kin = self.comm.allgather(e_kin)
        energy_kin = sum(e_kin)

        self.io_field.write_output_timeseries(N, t, "fluid_kinetic_energy", energy_kin)

    def compute_energy_bodyforce(self, N, t):
        if self.is_ale:
            d = self.alevar["d"]
        else:
            d = ufl.constantvalue.zero(self.dim)
        e_body_all = ufl.as_ufl(0)
        for n, M in enumerate(self.domain_ids):  # NOTE: In ALE fluid, J is already in f_body
            e_body_all += -ufl.dot(self.f_body[n], self.x_ref + d) * self.dx(M)

        e_body = fem.assemble_scalar(fem.form(e_body_all, entity_maps=self.io.entity_maps))
        e_body = self.comm.allgather(e_body)
        energy_body = sum(e_body)

        self.io_field.write_output_timeseries(N, t, "fluid_energy_bodyforce", energy_body)

    # computes the total strain energy and internal power of a membrane (reduced) solid model
    def compute_strain_energy_power_membrane(self, N, t):
        se_mem_all, ip_mem_all = ufl.as_ufl(0), ufl.as_ufl(0)
        for nm in range(len(self.bc_dict["membrane"])):
            internal = self.bc_dict["membrane"][nm].get("internal", False)

            if internal:
                fcts = self.bc_dict["membrane"][nm].get("facet_side", "+")
                se_mem_all += (self.bstrainenergy[nm])(fcts) * self.bmeasures[1](self.idmem[nm])
                ip_mem_all += (self.bintpower[nm])(fcts) * self.bmeasures[1](self.idmem[nm])
            else:
                se_mem_all += self.bstrainenergy[nm] * self.bmeasures[0](self.idmem[nm])
                ip_mem_all += self.bintpower[nm] * self.bmeasures[0](self.idmem[nm])

        se_mem = fem.assemble_scalar(fem.form(se_mem_all, entity_maps=self.io.entity_maps))
        se_mem = self.comm.allgather(se_mem)
        strain_energy_mem = sum(se_mem)

        ip_mem = fem.assemble_scalar(fem.form(ip_mem_all, entity_maps=self.io.entity_maps))
        ip_mem = self.comm.allgather(ip_mem)
        internal_power_mem = sum(ip_mem)

        if "strain_energy_membrane" in self.results_to_write:
            self.io_field.write_output_timeseries(N, t, "fluid_strain_energy_membrane", strain_energy_mem)
        if "internal_power_membrane" in self.results_to_write:
            self.io_field.write_output_timeseries(N, t, "fluid_internal_power_membrane", internal_power_mem)

    def compute_stabilization_powers(self, N, t):
        p_stab_supg_all, p_stab_lsic_all, p_stab_cross_all, p_stab_reysub_all = ufl.as_ufl(0), ufl.as_ufl(0), ufl.as_ufl(0), ufl.as_ufl(0)
        p_stab_pspg_all, p_stab_cip_all = [None]*self.num_domains, [None]*self.num_domains
        # NOTE: residual_p_strong for LSIC currently does not contain reduced continuity terms in case of multiphase flow...
        for n, M in enumerate(self.domain_ids):
            if self.num_dupl == 1:
                j = 0
            else:
                j = n
            if self.have_supg:
                p_stab_supg_all += self.vf.stab_supg(
                    self.scale_supg,
                    self.v,
                    self.v,
                    self.residual_v_strong[n],
                    self.tau_m[n],
                    self.dx(M),
                    w=self.alevar["w"],
                    F=self.alevar["Fale"],
                    symmetric=self.stab_symm,
                )
            if self.have_pspg:
                p_stab_pspg_all[n] = self.vf.stab_pspg(
                    self.scale_pspg,
                    self.p_[j],
                    self.residual_v_strong[n],
                    self.tau_m[n],
                    self.rho[n],
                    self.dx_p[j](M),
                    F=self.alevar["Fale"],
                    chi=self.phasevar["chi"],
                    rp=self.scheme_type["res_p"],
                )
            if self.have_lsic:
                p_stab_lsic_all += self.vf.stab_lsic(
                    self.scale_lsic,
                    self.v,
                    self.residual_p_strong[n],
                    self.tau_c[n],
                    self.rho[n],
                    self.dx(M),
                    F=self.alevar["Fale"],
                    chi=self.phasevar["chi"],
                    rp=self.scheme_type["res_p"],
                )
            if self.have_cross:
                p_stab_cross_all += self.vf.stab_cross(
                    self.scale_cross,
                    self.v,
                    self.v,
                    self.residual_v_strong[n],
                    self.tau_m[n],
                    self.dx(M),
                    w=self.alevar["w"],
                    F=self.alevar["Fale"],
                    chi=self.chi_m,
                )
            if self.have_reysub:
                p_stab_reysub_all += self.vf.stab_reysub(
                    self.scale_reysub,
                    self.rho[n],
                    self.v,
                    self.residual_v_strong[n],
                    self.tau_m[n],
                    self.dx(M),
                    w=self.alevar["w"],
                    F=self.alevar["Fale"],
                    chi=self.chi_m,
                )
            if self.have_cip:
                p_stab_cip_all[n] = self.vf.stab_cip(
                    self.scale_cip,
                    self.tau_cip[n],
                    self.rho[n],
                    self.p_[j],
                    self.p_[j],
                    self.bmeasures[-1],
                    F=self.alevar["Fale"],
                    chi=self.phasevar["chi"],
                )

        if self.have_supg:
            p_stab_supg = fem.assemble_scalar(fem.form(p_stab_supg_all, entity_maps=self.io.entity_maps))
            p_stab_supg = self.comm.allgather(p_stab_supg)
            power_supg = sum(p_stab_supg)
            self.io_field.write_output_timeseries(N, t, "fluid_power_supg", power_supg)

        if self.have_pspg:
            p_stab_pspg_all = sum(p_stab_pspg_all)
            p_stab_pspg = fem.assemble_scalar(fem.form(p_stab_pspg_all, entity_maps=self.io.entity_maps))
            p_stab_pspg = self.comm.allgather(p_stab_pspg)
            power_pspg = sum(p_stab_pspg)
            self.io_field.write_output_timeseries(N, t, "fluid_power_pspg", power_pspg)

        if self.have_lsic:
            p_stab_lsic = fem.assemble_scalar(fem.form(p_stab_lsic_all, entity_maps=self.io.entity_maps))
            p_stab_lsic = self.comm.allgather(p_stab_lsic)
            power_lsic = sum(p_stab_lsic)
            self.io_field.write_output_timeseries(N, t, "fluid_power_lsic", power_lsic)

        if self.have_cross:
            p_stab_cross = fem.assemble_scalar(fem.form(p_stab_cross_all, entity_maps=self.io.entity_maps))
            p_stab_cross = self.comm.allgather(p_stab_cross)
            power_cross = sum(p_stab_cross)
            self.io_field.write_output_timeseries(N, t, "fluid_power_cross", power_cross)

        if self.have_reysub:
            p_stab_reysub = fem.assemble_scalar(fem.form(p_stab_reysub_all, entity_maps=self.io.entity_maps))
            p_stab_reysub = self.comm.allgather(p_stab_reysub)
            power_reysub = sum(p_stab_reysub)
            self.io_field.write_output_timeseries(N, t, "fluid_power_reysub", power_reysub)

        if self.have_cip:
            p_stab_cip_all = sum(p_stab_cip_all)
            p_stab_cip = fem.assemble_scalar(fem.form(p_stab_cip_all, entity_maps=self.io.entity_maps))
            p_stab_cip = self.comm.allgather(p_stab_cip)
            power_cip = sum(p_stab_cip)
            self.io_field.write_output_timeseries(N, t, "fluid_power_cip", power_cip)

    def compute_geometric_conservation_law(self, N, t):  # Not used so far...
        geocons = ufl.as_ufl(0)
        J, J_old, J_mid = ufl.det(self.alevar["Fale"]), ufl.det(self.alevar["Fale_old"]), ufl.det(self.alevar["Fale_mid"])

        for n, M in enumerate(self.domain_ids):
            geocons += ((J - J_old) / (self.dt) - ufl.div(J_mid*ufl.inv(self.alevar["Fale_mid"])*self.alevar["w_mid"])) * self.dx(M)

        geocons_form = fem.assemble_scalar(fem.form(geocons, entity_maps=self.io.entity_maps))
        geocons_form = self.comm.allgather(geocons_form)
        geocons_total = abs(sum(geocons_form))

        utilities.print_status("Geometric conservation law: %.4e" % (geocons_total), self.comm)

    # rate equations
    def evaluate_rate_equations(self, t_abs):
        # take care of active stress
        if any(self.mem_active_stress):
            self.evaluate_active_stress()

    def set_problem_residual_jacobian_forms(self, pre=False):
        ts = time.time()
        utilities.print_status("FEM form compilation for fluid...", self.comm, e=" ")

        if not bool(self.io.duplicate_mesh_domains):
            if not pre:
                self.weakform_p = sum(self.weakform_p)
                self.weakform_lin_vp = sum(self.weakform_lin_vp)
                self.weakform_lin_pv = sum(self.weakform_lin_pv)
                self.weakform_lin_pp = sum(self.weakform_lin_pp)
            else:
                self.weakform_prestress_p = sum(self.weakform_prestress_p)
                self.weakform_lin_prestress_vp = sum(self.weakform_lin_prestress_vp)
                self.weakform_lin_prestress_pv = sum(self.weakform_lin_prestress_pv)
                self.weakform_lin_prestress_pp = sum(self.weakform_lin_prestress_pp)

        if not pre:
            self.res_v = fem.form(self.weakform_v, entity_maps=self.io.entity_maps)
            self.res_p = fem.form(self.weakform_p, entity_maps=self.io.entity_maps)
            self.jac_vv = fem.form(self.weakform_lin_vv, entity_maps=self.io.entity_maps)
            self.jac_vp = fem.form(self.weakform_lin_vp, entity_maps=self.io.entity_maps)
            self.jac_pv = fem.form(self.weakform_lin_pv, entity_maps=self.io.entity_maps)
            if self.num_dupl > 1:
                # make lists for offdiagonal block mat assembly
                self.jac_vp_ = [self.jac_vp]
                self.jac_pv_ = []
                for j in range(self.num_dupl):
                    self.jac_pv_.append([self.jac_pv[j]])
            self.jac_pp = fem.form(self.weakform_lin_pp, entity_maps=self.io.entity_maps)
            if self.num_dupl > 1:
                self.jac_pp_ = [[None] * self.num_dupl for _ in range(self.num_dupl)]
                for j in range(self.num_dupl):
                    self.jac_pp_[j][j] = self.jac_pp[j]
        else:
            self.res_v = fem.form(self.weakform_prestress_v, entity_maps=self.io.entity_maps)
            self.res_p = fem.form(self.weakform_prestress_p, entity_maps=self.io.entity_maps)
            self.jac_vv = fem.form(self.weakform_lin_prestress_vv, entity_maps=self.io.entity_maps)
            self.jac_vp = fem.form(self.weakform_lin_prestress_vp, entity_maps=self.io.entity_maps)
            self.jac_pv = fem.form(self.weakform_lin_prestress_pv, entity_maps=self.io.entity_maps)
            if self.num_dupl > 1:
                # make lists for offdiagonal block mat assembly
                self.jac_vp_ = [self.jac_vp]
                self.jac_pv_ = []
                for j in range(self.num_dupl):
                    self.jac_pv_.append([self.jac_pv[j]])
            self.jac_pp = fem.form(
                self.weakform_lin_prestress_pp,
                entity_maps=self.io.entity_maps,
            )
            if self.num_dupl > 1:
                self.jac_pp_ = [[None] * self.num_dupl for _ in range(self.num_dupl)]
                for j in range(self.num_dupl):
                    self.jac_pp_[j][j] = self.jac_pp[j]

        if self.have_robin_valve_implicit:
            self.dw_robin_valve_dz_form, self.drz_dp = [], []
            for i in range(self.num_valve_coupling_surf):
                self.dw_robin_valve_dz_form.append(
                    fem.form(
                        self.dw_robin_valve_dz[i],
                        entity_maps=self.io.entity_maps,
                    )
                )

        te = time.time() - ts
        utilities.print_status("t = %.4f s" % (te), self.comm)

    def set_problem_vector_matrix_structures(self, rom=None):
        ts = time.time()
        utilities.print_status("Creating vector and matrix data structures for fluid...", self.pbase.comm, e=" ")

        self.r_v = fem.petsc.assemble_vector(self.res_v)
        if self.num_dupl > 1:
            self.r_p = fem.petsc.assemble_vector(self.res_p, kind=PETSc.Vec.Type.MPI)
        else:
            self.r_p = fem.petsc.assemble_vector(self.res_p)

        self.K_vv = fem.petsc.assemble_matrix(self.jac_vv, self.dbcs)
        self.K_vv.assemble()
        if self.num_dupl > 1:
            self.K_vp = fem.petsc.assemble_matrix(self.jac_vp_, self.dbcs)
            self.K_pv = fem.petsc.assemble_matrix(self.jac_pv_)
        else:
            self.K_vp = fem.petsc.assemble_matrix(self.jac_vp, self.dbcs)
            self.K_pv = fem.petsc.assemble_matrix(self.jac_pv, self.dbcs_pres)
        self.K_vp.assemble()
        self.K_pv.assemble()

        if self.num_dupl > 1:
            self.K_pp = fem.petsc.assemble_matrix(self.jac_pp_, self.dbcs_pres)
        else:
            self.K_pp = fem.petsc.assemble_matrix(self.jac_pp, self.dbcs_pres)
        # we need to set this to apply pressure DBCs, at least in cases where this block is zero,
        # e.g. for Taylor-Hood approximations of incompressible flow without stabilization
        if bool(self.dbcs_pres):
            self.K_pp.setOption(PETSc.Mat.Option.NEW_NONZERO_ALLOCATION_ERR, False)
        self.K_pp.assemble()

        if self.have_robin_valve_implicit:
            self.r_z = PETSc.Vec().createMPI(size=self.num_valve_coupling_surf)
            self.K_zz = PETSc.Mat().createAIJ(
                size=(
                    self.num_valve_coupling_surf,
                    self.num_valve_coupling_surf,
                ),
                bsize=None,
                nnz=None,
                csr=None,
                comm=self.comm,
            )
            self.K_zz.setUp()

            self.row_ids = list(range(self.num_valve_coupling_surf))
            self.col_ids = list(range(self.num_valve_coupling_surf))

            # setup offdiagonal matrices
            locmatsize = self.V_v.dofmap.index_map.size_local * self.V_v.dofmap.index_map_bs
            matsize = self.V_v.dofmap.index_map.size_global * self.V_v.dofmap.index_map_bs
            # locmatsize_p = self.V_p.dofmap.index_map.size_local * self.V_p.dofmap.index_map_bs
            # matsize_p = self.V_p.dofmap.index_map.size_global * self.V_p.dofmap.index_map_bs

            self.k_vz_vec = []
            for i in range(len(self.col_ids)):
                self.k_vz_vec.append(fem.petsc.assemble_vector(self.dw_robin_valve_dz_form[i]))

            # self.k_zp_vec = []
            # for i in range(len(self.row_ids)):
            #     self.k_sp_vec.append(fem.petsc.assemble_vector(self.dcq_form[i]))

            self.dofs_coupling_v = [[]] * self.num_valve_coupling_surf

            self.k_vz_subvec, self.k_zp_subvec, sze_vz, sze_zp = [], [], [], []

            for n in range(self.num_valve_coupling_surf):
                # nds_p_local = fem.locate_dofs_topological(self.V_p, self.mesh.topology.dim-1, self.mt_b.indices[np.isin(self.mt_b.values, self.surface_vlv_ids[n])])
                # nds_p = np.array( self.V_v.dofmap.index_map.local_to_global(np.asarray(nds_p_local, dtype=np.int32)), dtype=np.int32 )
                # self.dofs_coupling_p[n] = PETSc.IS().createBlock(self.V_p.dofmap.index_map_bs, nds_p, comm=self.comm)
                #
                # self.k_zp_subvec.append( self.k_zp_vec[n].getSubVector(self.dofs_coupling_p[n]) )
                #
                # sze_zp.append(self.k_zp_subvec[-1].getSize())

                nds_v_local = fem.locate_dofs_topological(
                    self.V_v,
                    self.mesh.topology.dim - 1,
                    self.mt_b.indices[np.isin(self.mt_b.values, self.surface_vlv_ids[n])],
                )
                nds_v = np.array(
                    self.V_v.dofmap.index_map.local_to_global(np.asarray(nds_v_local, dtype=np.int32)),
                    dtype=np.int32,
                )
                self.dofs_coupling_v[n] = PETSc.IS().createBlock(self.V_v.dofmap.index_map_bs, nds_v, comm=self.comm)

                self.k_vz_subvec.append(self.k_vz_vec[n].getSubVector(self.dofs_coupling_v[n]))

                sze_vz.append(self.k_vz_subvec[-1].getSize())

            # derivative of fluid residual w.r.t. valve state variables
            self.K_vz = PETSc.Mat().createAIJ(
                size=(
                    (locmatsize, matsize),
                    (PETSc.DECIDE, self.num_valve_coupling_surf),
                ),
                bsize=None,
                nnz=self.num_valve_coupling_surf,
                csr=None,
                comm=self.comm,
            )
            self.K_vz.setUp()

            # # derivative of valve state residual w.r.t. fluid pressures
            # self.K_zp = PETSc.Mat().createAIJ(size=((PETSc.DECIDE,self.num_valve_coupling_surf),(locmatsize,matsize)), bsize=None, nnz=max(sze_sv), csr=None, comm=self.comm)
            # self.K_zp.setUp()
            # self.K_zp.setOption(PETSc.Mat.Option.ROW_ORIENTED, False)

        te = time.time() - ts
        utilities.print_status("t = %.4f s" % (te), self.comm)

    def assemble_residual(self, t, subsolver=None):
        # NOTE: we do not linearize integrated pressure-dependent valves w.r.t. p,
        # hence evaluation within the nonlinear solver loop may cause convergence problems
        # (linearization would mean that every velocity at the valve surface depends
        # on every pressure, which yields a fully dense matrix block!)
        # if self.have_robin_valve:
        #     self.evaluate_robin_valve(t)

        # assemble velocity rhs vector
        with self.r_v.localForm() as r_local:
            r_local.set(0.0)
        fem.petsc.assemble_vector(self.r_v, self.res_v)
        fem.petsc.apply_lifting(
            self.r_v,
            [self.jac_vv],
            [self.dbcs],
            x0=[self.v.x.petsc_vec],
            alpha=-1.0,
        )
        self.r_v.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
        fem.petsc.set_bc(self.r_v, self.dbcs, x0=self.v.x.petsc_vec, alpha=-1.0)

        # assemble pressure rhs vector
        with self.r_p.localForm() as r_local:
            r_local.set(0.0)
        fem.petsc.assemble_vector(self.r_p, self.res_p)
        if self.num_dupl > 1:
            if bool(self.dbcs_pres):
                raise RuntimeError("Double-check setting pressure DBCs on split pressure mesh!")
                for j in range(self.num_dupl):
                    fem.petsc.apply_lifting(
                        self.r_p,
                        [self.jac_pp[j]],
                        [self.dbcs_pres],
                        x0=[self.p_[j].x.petsc_vec],
                        alpha=-1.0,
                    )
        else:
            fem.petsc.apply_lifting(
                self.r_p,
                [self.jac_pp],
                [self.dbcs_pres],
                x0=[self.p.x.petsc_vec],
                alpha=-1.0,
            )
        self.r_p.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
        if self.num_dupl > 1:
            if bool(self.dbcs_pres):
                raise RuntimeError("Double-check setting pressure DBCs on split pressure mesh!")
                for j in range(self.num_dupl):
                    fem.petsc.set_bc(self.r_p, self.dbcs_pres, x0=self.p_[j].x.petsc_vec, alpha=-1.0)
        else:
            fem.petsc.set_bc(self.r_p, self.dbcs_pres, x0=self.p.x.petsc_vec, alpha=-1.0)

        self.r_list[0] = self.r_v
        self.r_list[1] = self.r_p

        if self.have_robin_valve_implicit:
            self.evaluate_dp_monitor(
                self.pu_,
                self.pd_,
                self.pint_u_,
                self.pint_d_,
                self.dp_,
                self.a_u_,
                self.a_d_,
                prnt=False,
            )
            self.evaluate_robin_valve_implicit(self.dp_)
            ls, le = self.z.getOwnershipRange()
            for i in range(ls, le):
                self.r_z[i] = self.z[i] - self.dp_[i]
            self.r_z.assemble()
            self.r_list[2] = self.r_z

    def assemble_stiffness(self, t, subsolver=None):
        # assemble system matrix
        self.K_vv.zeroEntries()
        fem.petsc.assemble_matrix(self.K_vv, self.jac_vv, self.dbcs)
        self.K_vv.assemble()

        # assemble system matrices
        self.K_vp.zeroEntries()
        if self.num_dupl > 1:
            fem.petsc.assemble_matrix(self.K_vp, self.jac_vp_, self.dbcs)
        else:
            fem.petsc.assemble_matrix(self.K_vp, self.jac_vp, self.dbcs)
        self.K_vp.assemble()

        self.K_pv.zeroEntries()
        if self.num_dupl > 1:
            fem.petsc.assemble_matrix(self.K_pv, self.jac_pv_, self.dbcs_pres)
        else:
            fem.petsc.assemble_matrix(self.K_pv, self.jac_pv, self.dbcs_pres)
        self.K_pv.assemble()

        self.K_pp.zeroEntries()
        if self.num_dupl > 1:
            fem.petsc.assemble_matrix(self.K_pp, self.jac_pp_, self.dbcs_pres)
        else:
            fem.petsc.assemble_matrix(self.K_pp, self.jac_pp, self.dbcs_pres)
        self.K_pp.assemble()

        self.K_list[0][0] = self.K_vv
        self.K_list[0][1] = self.K_vp
        self.K_list[1][0] = self.K_pv
        self.K_list[1][1] = self.K_pp

        if self.have_robin_valve_implicit:
            # offdiagonal v-z columns
            for i in range(len(self.col_ids)):
                with self.k_vz_vec[i].localForm() as r_local:
                    r_local.set(0.0)
                fem.petsc.assemble_vector(
                    self.k_vz_vec[i], self.dw_robin_valve_dz_form[i]
                )  # already multiplied by time-integration factor
                self.k_vz_vec[i].ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
                # set zeros at DBC entries
                fem.petsc.set_bc(self.k_vz_vec[i], self.dbcs, x0=self.v.x.petsc_vec, alpha=0.0)

            # set columns
            for i in range(len(self.col_ids)):
                # NOTE: only set the surface-subset of the k_vz vector entries to avoid placing unnecessary zeros!
                self.k_vz_vec[i].getSubVector(self.dofs_coupling_v[i], subvec=self.k_vz_subvec[i])
                self.K_vz.setValues(
                    self.dofs_coupling_v[i],
                    self.col_ids[i],
                    self.k_vz_subvec[i].array,
                    addv=PETSc.InsertMode.INSERT,
                )
                self.k_vz_vec[i].restoreSubVector(self.dofs_coupling_v[i], subvec=self.k_vz_subvec[i])

            self.K_vz.assemble()

            ls, le = self.K_zz.getOwnershipRange()
            for i in range(ls, le):
                self.K_zz.setValue(i, i, 1.0, addv=PETSc.InsertMode.INSERT)

            self.K_zz.assemble()

            self.K_list[0][2] = self.K_vz
            self.K_list[2][2] = self.K_zz
            # K_zp needed...
            # self.K_list[2][1] =

    def get_solver_index_sets(self, isoptions={}, blocked=False):
        if self.rom is not None:  # currently, ROM can only be on (subset of) first variable
            vvec_or0 = self.rom.V.getOwnershipRangeColumn()[0]
            vvec_ls = self.rom.V.getLocalSize()[1]
        else:
            vvec_or0 = self.v.x.petsc_vec.getOwnershipRange()[0]
            vvec_ls = self.v.x.petsc_vec.getLocalSize()

        offset_v = vvec_or0 + self.p.x.petsc_vec.getOwnershipRange()[0]
        iset_v = PETSc.IS().createStride(vvec_ls, first=offset_v, step=1, comm=self.comm)

        if isoptions["rom_to_new"]:
            iset_r = PETSc.IS().createGeneral(self.rom.im_rom_r, comm=self.comm)
            iset_v = iset_v.difference(iset_r)  # subtract
        iset_v.setBlockSize(self.v.x.petsc_vec.getBlockSize())

        offset_p = offset_v + vvec_ls
        iset_p = PETSc.IS().createStride(
            self.p.x.petsc_vec.getLocalSize(),
            first=offset_p,
            step=1,
            comm=self.comm,
        )
        iset_p.setBlockSize(self.p.x.petsc_vec.getBlockSize())

        if isoptions["rom_to_new"]:
            ilist = [iset_v, iset_p, iset_r]
        else:
            ilist = [iset_v, iset_p]

        return ilist

    # valve law on "immersed" surface (an internal boundary)
    def evaluate_robin_valve(self, t, dp_):
        # dp_ = pd_ - pu_ (downstream minus upstream)
        for m in range(len(self.bc_dict["robin_valve"])):
            # try to set time if present in expression
            try:
                self.beta_valve_max_expr[m].t = t
            except:
                pass

            try:
                self.beta_valve_min_expr[m].t = t
            except:
                pass

            if self.bc_dict["robin_valve"][m]["type"] == "dp":
                dp_id = self.bc_dict["robin_valve"][m]["dp_monitor_id"]
                if dp_[dp_id] > 0.0:
                    self.beta_valve[m].interpolate(self.beta_valve_max_expr[m].evaluate)
                else:
                    self.beta_valve[m].interpolate(self.beta_valve_min_expr[m].evaluate)

            elif self.bc_dict["robin_valve"][m]["type"] == "dp_smooth":  # min, max values have to be spatially constant (no expression!) in this case...
                beta = expression.template()
                dp_id = self.bc_dict["robin_valve"][m]["dp_monitor_id"]
                epsilon = self.bc_dict["robin_valve"][m]["epsilon"]
                beta.val = (
                    0.5
                    * (self.beta_valve_max_expr[m].val - self.beta_valve_min_expr[m].val)
                    * (ufl.tanh(dp_[dp_id] / epsilon) + 1.0)
                    + self.beta_valve_min_expr[m].val
                )
                self.beta_valve[m].interpolate(beta.evaluate)

            elif self.bc_dict["robin_valve"][m]["type"] == "temporal":
                to, tc = (
                    self.bc_dict["robin_valve"][m]["to"],
                    self.bc_dict["robin_valve"][m]["tc"],
                )
                if to > tc:
                    if t < to and t >= tc:
                        self.beta_valve[m].interpolate(self.beta_valve_max_expr[m].evaluate)
                    if t >= to or t < tc:
                        self.beta_valve[m].interpolate(self.beta_valve_min_expr[m].evaluate)
                else:
                    if t < to or t >= tc:
                        self.beta_valve[m].interpolate(self.beta_valve_max_expr[m].evaluate)
                    if t >= to and t < tc:
                        self.beta_valve[m].interpolate(self.beta_valve_min_expr[m].evaluate)

            else:
                raise ValueError("Unknown Robin valve type!")

            self.beta_valve[m].x.scatter_forward()
            # old and mid values the same here - since currently used only with old state!
            self.beta_valve_old[m].x.array[:] = self.beta_valve[m].x.array
            self.beta_valve_old[m].x.scatter_forward()
            self.beta_valve_mid[m].x.array[:] = self.beta_valve[m].x.array
            self.beta_valve_mid[m].x.scatter_forward()

    # valve law on "immersed" surface (an internal boundary) - implicit version
    def evaluate_robin_valve_implicit(self, dp_):
        # dp_ = pd_ - pu_ (downstream minus upstream)
        for m in range(self.num_valve_coupling_surf):
            if self.bc_dict["robin_valve_implicit"][m]["type"] == "dp":
                dp_id = self.bc_dict["robin_valve_implicit"][m]["dp_monitor_id"]
                if dp_[dp_id] > 0.0:
                    self.beta_valve[m].interpolate(self.beta_valve_max_expr[m].evaluate)
                else:
                    self.beta_valve[m].interpolate(self.beta_valve_min_expr[m].evaluate)

            elif self.bc_dict["robin_valve_implicit"][m]["type"] == "dp_smooth":
                beta = expression.template()
                dp_id = self.bc_dict["robin_valve_implicit"][m]["dp_monitor_id"]
                epsilon = self.bc_dict["robin_valve_implicit"][m]["epsilon"]
                beta.val = (
                    0.5
                    * (self.beta_valve_max_expr[m].val - self.beta_valve_min_expr[m].val)
                    * (ufl.tanh(dp_[dp_id] / epsilon) + 1.0)
                    + self.beta_valve_min_expr[m].val
                )
                self.beta_valve[m].interpolate(beta.evaluate)

            else:
                raise ValueError("Unknown implicit Robin valve type!")

            self.beta_valve[m].interpolate(beta.evaluate)

    def evaluate_dp_monitor(self, pu_, pd_, pint_u_, pint_d_, dp_, a_u_, a_d_, prnt=True):
        for m in range(len(self.bc_dict["dp_monitor"])):
            # area of up- and downstream surfaces
            au = fem.assemble_scalar(a_u_[m])
            au = self.comm.allgather(au)
            au_ = sum(au)

            ad = fem.assemble_scalar(a_d_[m])
            ad = self.comm.allgather(ad)
            ad_ = sum(ad)

            # assert that the two parts of the valve are actually of same size
            # acutally not needed - domain partitioning should assert this...
            # assert(np.isclose(au_, ad_))

            # surface-averaged pressures on up- and downstream sides
            pu = (1.0 / au_) * fem.assemble_scalar(pint_u_[m])
            pu = self.comm.allgather(pu)
            pu_[m] = sum(pu)

            pd = (1.0 / ad_) * fem.assemble_scalar(pint_d_[m])
            pd = self.comm.allgather(pd)
            pd_[m] = sum(pd)

            dp_[m] = sum(pd) - sum(pu)

            if prnt:
                utilities.print_status(
                    "dp ID " + str(self.bc_dict["dp_monitor"][m]["id"]) + ": pu = %.4e, pd = %.4e" % (pu_[m], pd_[m]),
                    self.comm,
                )

    def evaluate_flux_monitor(self, qv_, q_, prnt=True):
        for m in range(len(self.bc_dict["flux_monitor"])):
            q = fem.assemble_scalar(q_[m])
            q = self.comm.allgather(q)
            qv_[m] = sum(q)

            if prnt:
                utilities.print_status(
                    "Flux ID " + str(self.bc_dict["flux_monitor"][m]["id"]) + ": q = %.4e" % (qv_[m]),
                    self.comm,
                )

    def chi_clipped(self, phi, a, b, eps, smooth_clip=None):
        chi = (phi - a) / (b - a)
        # hard transition with kinks - may cause problems in Newton!
        if smooth_clip is None:
            return ufl.conditional(
                ufl.lt(phi, a),
                0.0,
                ufl.conditional(
                    ufl.gt(phi, b),
                    1.0,
                    chi
                )
            )
        else:
            if smooth_clip=="cubic" or smooth_clip=="quintic":
                assert(eps > 0.0 and eps < 0.5 * (b - a))
                m = 1.0 / (b - a)
                # Cubic/quintic Hermite shape:
                # h(0)=0, h'(0)=0, h(1)=1, h'(1)=1
                def h(t):
                    if smooth_clip=="cubic":
                        return 2.0*t**2 - t**3
                    elif smooth_clip=="quintic":
                        return 3.0*t**5 - 8.0*t**4 + 6.0*t**3
                    else:
                        raise ValueError("Unknown smooth method. Choose 'cubic' or 'quintic'!")

                # lower smoothing on [a, a+eps]
                t_low = (phi - a) / eps
                chi_low = m * eps * h(t_low)

                # upper smoothing on [b-eps, b]
                t_up = (b - phi) / eps
                chi_up = 1.0 - m * eps * h(t_up)

                return ufl.conditional(
                    ufl.lt(phi, a),
                    0.0,
                    ufl.conditional(
                        ufl.lt(phi, a + eps),
                        chi_low,
                        ufl.conditional(
                            ufl.lt(phi, b - eps),
                            chi,
                            ufl.conditional(
                                ufl.lt(phi, b),
                                chi_up,
                                1.0
                            )
                        )
                    )
                )
            # optimally smooth at transitions, but steeper (and hence stiffer) in interface zone
            elif smooth_clip=="cos":
                return ufl.conditional(
                    ufl.lt(phi, a),
                    0.0,
                    ufl.conditional(
                        ufl.gt(phi, b),
                        1.0,
                        0.5*(1.0 - ufl.cos(np.pi*(phi-a)/(b-a)))
                    )
                )
            # smoothes outside of linear transition region - ATTENTION: Too large epsilons give too slow density transitions to desired values away from interface zone!
            elif smooth_clip=="quad":
                m = 1.0 / (b - a)

                chi_lower_quad = m / (4.0 * eps) * (phi - (a - eps))**2
                chi_upper_quad = 1.0 - m / (4.0 * eps) * ((b + eps) - phi)**2

                return ufl.conditional(
                    ufl.le(phi, a - eps),
                    0.0,
                    ufl.conditional(
                        ufl.le(phi, a + eps),
                        chi_lower_quad,
                        ufl.conditional(
                            ufl.le(phi, b - eps),
                            chi,
                            ufl.conditional(
                                ufl.le(phi, b + eps),
                                chi_upper_quad,
                                1.0,
                            ),
                        ),
                    ),
                )

            else:
                raise ValueError("Unknown smooth method. Choose 'cos', 'cubic', or 'quintic'!")

    def chi_mask(self, chi, eps, dmin):
        return ufl.conditional(
            ufl.le(chi, 0.0),
            1.0,
            ufl.conditional(
                ufl.lt(chi, eps),
                dmin + (1.0 - dmin) * 0.5 * (1.0 + ufl.cos(np.pi * chi / eps)),
                ufl.conditional(
                    ufl.le(chi, 1.0 - eps),
                    dmin,
                    ufl.conditional(
                        ufl.lt(chi, 1.0),
                        dmin + (1.0 - dmin) * 0.5 * (1.0 + ufl.cos(np.pi * (1.0 - chi) / eps)),
                        1.0
                    )
                )
            )
        )

    ### now the base routines for this problem

    def read_restart(self, sname, N):
        # read restart information
        if self.pbase.restart_step > 0:
            self.io_field.readcheckpoint(N)

    def evaluate_initial(self):
        if self.have_flux_monitor:
            self.evaluate_flux_monitor(self.qv_old_, self.q_old_)
            for k in self.qv_old_:
                self.qv_[k] = self.qv_old_[k]
        if self.have_dp_monitor:
            self.evaluate_dp_monitor(
                self.pu_old_,
                self.pd_old_,
                self.pint_u_old_,
                self.pint_d_old_,
                self.dp_old_,
                self.a_u_old_,
                self.a_d_old_,
            )
            for k in self.pu_old_:
                self.pu_[k] = self.pu_old_[k]
            for k in self.pd_old_:
                self.pd_[k] = self.pd_old_[k]
        if self.have_robin_valve:
            self.evaluate_robin_valve(self.pbase.t_init, self.dp_old_)

    def write_output_ini(self):
        self.io_field.write_output(writemesh=True)

    def write_output_pre(self):
        if "fibers" in self.results_to_write and self.io.write_results_every > 0:
            for i in range(len(self.fibarray)):
                fib_proj = project(
                    self.fib_func[i],
                    self.V_v,
                    self.dx,
                    domids=self.domain_ids,
                    nm="Fiber" + str(i + 1),
                    comm=self.comm,
                    entity_maps=self.io.entity_maps,
                )
                self.io_field.write_output_pre(fib_proj, self.V_out_vector, 0.0, "fib_" + self.fibarray[i])

    def evaluate_pre_solve(self, t, N, dt, om=1.0):
        # set dt from main loop - may be variable
        self.dt.value = dt
        self.om.value = om
        # set time-dependent functions
        self.ti.set_time_funcs(t, dt)

        # evaluate rate equations
        self.evaluate_rate_equations(t)

        # DBC from files
        if self.bc.have_dirichlet_fileseries:
            for m in self.ti.funcs_data:
                file = list(m.values())[0].replace("*", str(N))
                func = list(m.keys())[0]
                self.io.readfunction(func, file)
                sc = m["scale"]
                if sc != 1.0:
                    func.x.petsc_vec.scale(sc)

    def evaluate_post_solve(self, t, N):
        if self.have_flux_monitor:
            self.evaluate_flux_monitor(self.qv_, self.q_)
        if self.have_dp_monitor:
            self.evaluate_dp_monitor(
                self.pu_,
                self.pd_,
                self.pint_u_,
                self.pint_d_,
                self.dp_,
                self.a_u_,
                self.a_d_,
            )
        if self.have_robin_valve:
            self.evaluate_robin_valve(t, self.dp_)
        if "internal_power" in self.results_to_write:
            self.compute_internal_power(N, t)
        if "kinetic_power" in self.results_to_write:
            self.compute_kinetic_power(N, t)
        if "power_bodyforce" in self.results_to_write:
            self.compute_power_bodyforce(N, t)
        if "membrane" in self.bc_dict.keys() and (
            "strain_energy_membrane" in self.results_to_write or "internal_power_membrane" in self.results_to_write
        ):
            self.compute_strain_energy_power_membrane(N, t)
        if "dissipation" in self.results_to_write:
            self.compute_energy_dissipation(N, t)
        if "kinetic_energy" in self.results_to_write:
            self.compute_kinetic_energy(N, t)
        if "energy_bodyforce" in self.results_to_write:
            self.compute_energy_bodyforce(N, t)
        if "stabilization_powers" in self.results_to_write and self.stabilization is not None:
            self.compute_stabilization_powers(N, t)
        # report mass conservation if requested
        if self.io.report_conservation_properties:
            self.compute_mass_conservation(N, t)

    def set_output_state(self, t):
        pass

    def write_output(self, N, t, msh=False):
        self.io_field.write_output(N=N, t=t)

    def update(self):
        # update - velocity, acceleration, pressure, all internal variables, all time functions
        self.ti.update_timestep(
            self.v,
            self.v_old,
            self.v_veryold,
            self.acc_expr,
            self.a_old,
            self.p,
            self.p_old,
            self.internalvars,
            self.internalvars_old,
            uf_expr=self.ufluid_expr,
            uf_old=self.uf_old,
            uf_veryold=self.uf_veryold,
            accmom_expr=self.accmom_expr,
            amom_old=self.amom_old,
            Jrhodot_m_expr=self.Jrhodot_m_expr,
            Jrhodot_m_old=self.Jrhodot_m_old,
            Jrhodot_c_expr=self.Jrhodot_c_expr,
            Jrhodot_c_old=self.Jrhodot_c_old,
        )

        # update monitor dicts
        if self.have_flux_monitor:
            for k in self.qv_:
                self.qv_old_[k] = self.qv_[k]
        if self.have_dp_monitor:
            for k in self.pu_:
                self.pu_old_[k] = self.pu_[k]
            for k in self.pd_:
                self.pd_old_[k] = self.pd_[k]

    def print_to_screen(self):
        pass

    def induce_state_change(self):
        pass

    def write_restart(self, sname, N, force=False):
        self.io_field.write_restart(N, force=force)

    def check_abort(self, t):
        pass

    def destroy(self):
        self.io_field.close_output_files()


class FluidmechanicsSolver(solver_base):
    def initialize_nonlinear_solver(self):
        self.pb.set_problem_residual_jacobian_forms(pre=self.pb.pre)
        self.pb.set_problem_vector_matrix_structures()

        self.evaluate_assemble_system_initial()

        # initialize nonlinear solver class
        self.solnln = solver_nonlin.solver_nonlinear([self.pb], self.solver_params)

    def solve_initial_state(self):
        # consider consistent initial acceleration
        if (
            self.pb.fluid_governing_type == "navierstokes_transient"
            or self.pb.fluid_governing_type == "stokes_transient"
        ) and self.pb.pbase.restart_step == 0:
            ts = time.time()
            utilities.print_status(
                "Setting forms and solving for consistent initial acceleration...",
                self.pb.comm,
                e=" ",
            )

            # weak form at initial state for consistent initial acceleration solve
            weakform_a = self.pb.deltaW_kin_old + self.pb.deltaW_int_old - self.pb.deltaW_ext_old
            res_a = fem.form(weakform_a, entity_maps=self.pb.io.entity_maps)

            # solve for consistent initial acceleration a_old
            if self.pb.ti.discretely_conservative:
                weakform_lin_aa = ufl.as_ufl(0)
                for n in range(self.pb.num_domains):
                    weakform_lin_aa += ufl.derivative(weakform_a, self.pb.amom_old[n], self.pb.dv)  # actually linear in amom_old

                jac_aa = fem.form(weakform_lin_aa, entity_maps=self.pb.io.entity_maps)
                for n in range(self.pb.num_domains):
                    self.solnln.solve_consistent_init(res_a, jac_aa, self.pb.amom_old[n])
            else:
                weakform_lin_aa = ufl.derivative(weakform_a, self.pb.a_old, self.pb.dv)  # actually linear in a_old
                jac_aa = fem.form(weakform_lin_aa, entity_maps=self.pb.io.entity_maps)
                self.solnln.solve_consistent_init(res_a, jac_aa, self.pb.a_old)

            te = time.time() - ts
            utilities.print_status("t = %.4f s" % (te), self.pb.comm)

    def solve_nonlinear_problem(self, t, N):
        self.solnln.newton(t, N)

    def print_timestep_info(self, N, t, dt, Nmax, ni, li, wt):
        # print time step info to screen
        self.pb.ti.print_timestep(N, t, dt, Nmax, self.solnln.lsp, ni=ni, li=li, wt=wt)

    def solve_initial_prestress(self):
        utilities.print_prestress("start", self.pb.comm)

        if self.pb.prestress_ptc:
            self.solnln.PTC = True

        for N in range(1, self.pb.prestress_numstep + 1):
            wts = time.time()

            tprestr = N * self.pb.prestress_dt

            self.pb.ti.set_time_funcs_pre(tprestr)

            self.solnln.newton(tprestr, N)

            # update uf_pre
            self.pb.ki.prestress_update(self.pb.prestress_dt, self.pb.v.x.petsc_vec)
            utilities.print_prestress("updt", self.pb.comm)

            # update fluid velocity: v_old <- v
            if self.pb.prestress_kinetic != "none":
                self.pb.v_old.x.petsc_vec.axpby(1.0, 0.0, self.pb.v.x.petsc_vec)
                self.pb.v_old.x.petsc_vec.ghostUpdate(
                    addv=PETSc.InsertMode.INSERT,
                    mode=PETSc.ScatterMode.FORWARD,
                )

            wt = time.time() - wts

            # print time step info to screen
            self.pb.ti.print_prestress_step(
                N,
                tprestr,
                self.pb.prestress_numstep,
                self.solnln.lsp,
                ni=self.solnln.ni,
                li=self.solnln.li,
                wt=wt,
            )

        utilities.print_prestress("end", self.pb.comm)

        # write prestress displacement (given that we want to write the fluid displacement)
        if "fluiddisplacement" in self.pb.results_to_write and self.pb.io.write_results_every > 0:
            self.pb.io_field.write_output_pre(self.pb.uf_pre, self.pb.V_out_vector, 0.0, "fluiddisplacement_pre")

        if self.pb.prestress_initial_only:
            # it may be convenient to write the prestress displacement field to a file for later read-in
            self.pb.io.writefunction(
                self.pb.uf_pre,
                self.pb.io.output_path_pre + "/results_" + self.pb.pbase.simname + "_fluiddisplacement_pre",
            )
            if bool(self.pb.io.duplicate_mesh_domains):
                for m, mp in enumerate(self.pb.io.duplicate_mesh_domains):
                    # TODO: Might not work for duplicate mesh, since we do not have the input node indices (do we...?)
                    self.pb.io.writefunction(
                        self.pb.p_[m],
                        self.pb.io.output_path_pre
                        + "/results_"
                        + self.pb.pbase.simname
                        + "_pressure"
                        + str(m + 1)
                        + "_pre",
                    )
            else:
                self.pb.io.writefunction(
                    self.pb.p_[0],
                    self.pb.io.output_path_pre + "/results_" + self.pb.pbase.simname + "_pressure_pre",
                )
            utilities.print_status(
                "Prestress only done. To resume, set file path(s) in 'prestress_from_file' and read in uf_pre.",
                self.pb.comm,
            )
            os._exit(0)

        # reset state
        self.pb.v.x.petsc_vec.set(0.0)
        self.pb.v.x.petsc_vec.ghostUpdate(addv=PETSc.InsertMode.INSERT, mode=PETSc.ScatterMode.FORWARD)
        self.pb.v_old.x.petsc_vec.set(0.0)
        self.pb.v_old.x.petsc_vec.ghostUpdate(addv=PETSc.InsertMode.INSERT, mode=PETSc.ScatterMode.FORWARD)

        # reset PTC flag to what it was
        if self.pb.prestress_ptc:
            self.solnln.PTC = self.solver_params.get("ptc", False)

        # now build main (non-prestress) forms
        self.pb.set_problem_residual_jacobian_forms()


# prestress solver, to be called from other (coupled) problems
class FluidmechanicsSolverPrestr(FluidmechanicsSolver):
    def __init__(self, problem, solver_params):
        self.pb = problem
        self.solver_params = solver_params

        self.initialize_nonlinear_solver()

    def initialize_nonlinear_solver(self):
        # initialize nonlinear solver class
        self.solnln = solver_nonlin.solver_nonlinear([self.pb], self.solver_params)

    def solve_initial_state(self):
        raise RuntimeError("You should not be here!")
