#!/usr/bin/env python3

"""
Two-phase flow rising bubble in gravitational field
"""

import ambit_fe

import numpy as np
from pathlib import Path


def main():
    basepath = str(Path(__file__).parent.absolute())

    # cases (1,2) from ten Eikelder et al. (2024), Brunk and ten Eikelder (2026)
    case = 2

    formulation = "p2p1"  # p2p1, p1p1

    if formulation=="p2p1":
        order_vel = 2
        stabilization = None
    elif formulation=="p1p1":
        order_vel = 1
        stabilization = {
            "types": {"supg":   True,
                      "pspg":   True,
                      "cross":  True,
                      "reysub": True,
                      "lsic":   False,
                      "cip":    False},
            "full_rbvms_coupled": False,
            "dscales": {"supg": 1e-3, "pspg": 1e-3, "cross": 1e-3, "reysub": 1e-3, "lsic": 1e-3, "cip": 1e-3},
            "mask_bulk": {"tau_m": False, "tau_c": False, "eps": 0.001, "dmin_m": 0.0, "dmin_c": 0.0, "previous_state": False},
            "cscales": {"ct": 2.0, "cv": 2.0, "cnu": 4.0},
            "stab_params": "dt_vel_visc",  # dt_vel, dt_vel_visc, const
            "stab_params_previous_state": False,
            "vscale": 1.0,  # only for stab_params const
            "scheme_type": {"res_v": "full", "res_p": "full"},
            "symmetric": False,
        }
    else:
        raise ValueError("Unknown formulation")

    IO_PARAMS = {
        # problem type 'fluid_multiphase': Navier-Stokes Cahn-Hilliard equations
        "problem_type": "fluid_multiphase",
        # at which step frequency to write results (set to 0 in order to not write any output)
        "write_results_every": 1,
        "write_restart_every": -1,
        "restart_step": 0,
        "indicate_results_by": "step0",
        # where to write the output to
        "output_path": basepath + "/tmp/",
        # mesh command that uses dolfinx internal mesh creation of simple domains (here a rectangular 2D grid)
        "mesh_domain": {"type": "rectangle", "celltype": "quadrilateral", "coords_a": [0.0, 0.0], "coords_b": [1.0, 2.0], "meshsize": [128,256]}, # 32,64   64,128   128,256
        # which results to write
        "results_to_write": {"fluid": ["velocity", "pressure", "density", "dissipation", "kinetic_energy", "energy_bodyforce"],
                             "phasefield": ["phase", "potential",  "dissipation", "energy", "phasevolumes"]},
        # the 'midfix' for all simulation result file names: will be results_<simname>_<field>.xdmf/.h5
        "simname": "fluid_multiphase_rising_bubble_"+formulation+"_case"+str(case),
        # write the initial fields (e.g., the phase field, for visualization/checks)
        "write_initial_fields": True,
        # write iteration counters and solver timings
        "write_counters": True,
        # report mass and phase field conservation
        "report_conservation_properties": True,
    }

    # add elements in x direction to output name for distinction of results...
    IO_PARAMS["simname"] += "_elx"+str(IO_PARAMS["mesh_domain"]["meshsize"][0])

    h = 1.0/IO_PARAMS["mesh_domain"]["meshsize"][0] # element edge length
    eps = 0.64*h # 1.28*h (ten Eikelder et al. (2024)), 0.64*h (Brunk and ten Eikelder (2026))

    """
    The initial phase field (phi=-1 is surrounding fluid 1, phi=1 is bubble)
    """
    class expr1:
        def __init__(self):
            self.t = 0
            self.R_0 = 0.25
            self.x_c = np.asarray([0.5, 0.5, 0.0])

        def evaluate(self, x):
            d = np.sqrt( (x[0]-self.x_c[0])**2.0 + (x[1]-self.x_c[1])**2.0 + (x[2]-self.x_c[2])**2.0 )
            val = np.tanh((self.R_0 - d)/(np.sqrt(2.0)*eps))  # phi in [-1,1]
            return (
                np.full(x.shape[1], val),
            )

    """
    Parameters for the global time control
    """
    CONTROL_PARAMS = {"maxtime": 3.0,
                      "dt": 0.128*h, # from ten Eikelder et al. (2024)
                      "initial_fields": [expr1, None],
                      }

    """
    Parameters for the linear and nonlinear solution schemes
    """
    SOLVER_PARAMS = {
        "solve_type": "direct",   # direct, iterative
        "direct_solver": "mumps",
        # BEGIN: Settings for iterative solver
        "iterative_solver": "fgmres",
        "petsc_options_ksp": {"ksp_gmres_modifiedgramschmidt": True, "ksp_gmres_restart": 1000},
        "block_precond": "BGS_outer",  # Schur2x2_outer, BGS_outer
        # Here, first do CH, then fluid - use direct precs to test BGS
        "precond_fields": [#### iterative
                           # {"prec": {"s2x2": [{"prec": "amg"},{"prec": "amg"}]}, "blocks": [3,2]},  # CH-mu,phi
                           # {"prec": {"s2x2": [{"prec": "amg"},{"prec": "amg"}]}, "blocks": [0,1]},  # fluid-v,p
                           #### direct solvers in Schur precs
                           # {"prec": {"s2x2": [{"prec": "direct"},{"prec": "direct"}]}, "blocks": [3,2]},  # CH-mu,phi
                           # {"prec": {"s2x2": [{"prec": "direct"},{"prec": "direct"}]}, "blocks": [0,1]},  # fluid-v,p
                           #### direct outers
                           # {"prec": "direct", "blocks": [3,2]},  # CH-mu,phi
                           # {"prec": "direct", "blocks": [0,1]},  # fluid-v,p
                           #### direct full (should converge in 1 GMRES it.!)
                           {"prec": "direct", "blocks": [0,1,2,3]}
                           ],
        "tol_lin_rel": 1e-5,
        "tol_lin_abs": 1e-8,
        "lin_norm_type": "unpreconditioned",
        "print_liniter_every": 50,
        "max_liniter": 500,
        # END: Settings for iterative solver
        # "maxiter": 10,
        "tol_res": [1e-5, 1e-5, 1e-5, 1e-5],
        "tol_inc": [1e-3, 1e-1, 1e-3, 1e-3],
    }

    """
    Parameters for the fluid mechanics time integration scheme
    """
    TIME_PARAMS_FLUID = {"timint": "bdf2",
                         "theta_ost": 0.5, # not used (only for OST timint)
                         "fluid_governing_type": "navierstokes_transient",
                         "eval_nonlin_terms": "midpoint", # midpoint, trapezoidal - irrelevant for BDF2 scheme
                         "continuity_at_midpoint": True, # Should use midpoint if time derivative (drho/dt) is involved... irrelevant for BDF2 scheme
                         "discretely_conservative": True} # Treat d(rho*v)/dt as the time-evolving quantity in momentum, rather than applying product rule in time-integrator - gives more or less identical results

    """
    Parameters for the Cahn-Hilliard time integration scheme
    """
    TIME_PARAMS_PF = {"timint": "bdf2",
                      "theta_ost": 0.5, # not used (only for OST timint)
                      "eval_nonlin_terms": "midpoint", # midpoint, trapezoidal - irrelevant for BDF2 scheme
                      "potential_at_midpoint": False} # irrelevant for BDF2 scheme

    """
    Finite element parameters for fluid: Taylor-Hood elements with quadratic approximation for the velocity and linear approximation for the pressure
    Conservative formulation of the governing equations (mandatory for multiphase flow)
    """
    FEM_PARAMS_FLUID = {"order_vel": order_vel,
                        "order_pres": 1,
                        "quad_degree": 9,
                        "momentum_formulation": "energy_split",  # conservative or energy_split Navier-Stokes formulation - mandatory for CH-NS
                        "continuity_formulation": "reduced",  # conservative (standard continuity), reduced (Brunk and ten Eikelder (2026) version, where continuity is partly consolidated with Cahn-Hilliard flux term) - give identical results
                        "stabilization": stabilization,
                       }

    """
    Finite element parameters for phase field model (Cahn-Hilliard equations): here linear finite elements for both phase (phi) and potential (mu)
    """
    FEM_PARAMS_PF = {"order_phi": 1, "order_mu": 1, "quad_degree": 9,
                     "phi_range" : [-1.0, 1.0]}

    """
    Parameters that govern the coupling between fluid and phase field model
    """
    COUPLING_PARAMS = {"capillary_force_from_korteweg_stress": False,  # get capillary force from divergence of Korteweg stress; if False, use "phi \grad mu" as bulk capillary "body" force (same in theory, but has impact if fluid carries Neumann boundary conditions - if the interface could exert a force on the fluid boundary)
                       "clip_phi_param_eval": {"density_mom_dt": True, "density_mom": True, "density_cont": False, "density_grav": True, "viscosity": True},  # clip phi range such that material parameters (density, viscosity) are not affected by phi overshoots...
                       "smooth_clip": "cubic",  # None, "cubic", "quintic" - how to smooth the clipped region in case "clip_phi_param_eval" is True
                       "epsilon_clip": 1e-2}  # smoothing parameter ("smooth_clip":None is reproduced for epsilon --> 0)

    # fluid1 is surrounding, fluid2 is bubble
    if case==1:
        rho1 = 1000.0
        rho2 = 100.0
        eta1 = 10.0
        eta2 = 1.0
        sig = 24.5 # surface energy density coefficient
    elif case==2:
        rho1 = 1000.0
        rho2 = 1.0
        eta1 = 10.0   # NOTE: Ambiguity code (10.0) vs. papers (1.0) - Author confirmation by M. ten Eikelder: 10.0 is the correct value!
        eta2 = 0.1
        sig = 1.96 # surface energy density coefficient
    else:
        raise ValueError("Unknown case.")
    zeta = 0.0

    sigtilde = 3.*sig/(2.*np.sqrt(2.))

    class locate_all:
        def evaluate(self, x):
            return np.full(x.shape[1], True, dtype=bool)

    """
    Constitutive parameters for the fluid
    """
    MATERIALS_FLUID = {"MAT1": {"newtonian": {"eta1": eta1, "eta2": eta2, "zeta1": zeta, "zeta2": zeta},
                                "inertia": {"rho1": rho1, "rho2": rho2},
                                "id": locate_all(),
                                "bodyforce": {"dir": [0.0, -1.0, 0.0], "val": 0.98, "scale_density": True}}}

    """
    Constitutive parameters for the phase field
    """
    MATERIALS_PF = {"MAT1": {"diffusive_flux": {"grad_pot": {"mobility": "degenerate",
                                                             "eps_m": 0.0,
                                                             "exponent": 1.0,
                                                             "M0": 0.1*eps**2.0}},  # Mobility [m^5/(Pa s)]
                             "potential": {"ginzburg_landau": {"D": sigtilde/(4.*eps),   # Bulk free-energy parameter [Pa/m^3]
                                                               "kappa": sigtilde*eps}},  # Gradient energy coefficient [Pa/m]
                                                  "id": locate_all()}}

    """
    Some locators for boundary conditions
    """
    class locate_top_bottom:
        def evaluate(self, x):
            top_b = np.isclose(x[1], 2.0)
            bottom_b = np.isclose(x[1], 0.0)
            return np.logical_or(top_b, bottom_b)

    class locate_left_right:
        def evaluate(self, x):
            left_b = np.isclose(x[0], 0.0)
            right_b = np.isclose(x[0], 1.0)
            return np.logical_or(left_b, right_b)

    class locate_center:
        def evaluate(self, x):
            ctr_x = np.isclose(x[0], 0.5)
            ctr_y = np.isclose(x[1], 1.0)
            return np.logical_and(ctr_x, ctr_y)

    """
    Fluid boundary conditions
    """
    BC_DICT_FLUID = {
        "dirichlet" : [{"id": [locate_top_bottom()], "dir": "all", "val": 0.0},
                       {"id": [locate_left_right()], "dir": "x", "val": 0.0}],
        "dirichlet_pres" : [{"id": [locate_center()], "dir": "all", "val": 0.0}], # fix pressure in middle of domain to have a well-defined pressure level
    }

    """
    Phase field booundary conditions
    """
    BC_DICT_PF = { }


    # problem setup
    problem = ambit_fe.ambit_main.Ambit(
        IO_PARAMS,
        CONTROL_PARAMS,
        [[TIME_PARAMS_FLUID], [TIME_PARAMS_PF]],
        SOLVER_PARAMS,
        [[FEM_PARAMS_FLUID], [FEM_PARAMS_PF]],
        [[MATERIALS_FLUID], [MATERIALS_PF]],
        [[BC_DICT_FLUID], [BC_DICT_PF]],
        coupling_params=COUPLING_PARAMS,
    )

    # problem solve
    problem.solve_problem()


if __name__ == "__main__":
    main()
