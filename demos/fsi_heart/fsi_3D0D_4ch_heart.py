#!/usr/bin/env python3

import ambit_fe

import sys
import numpy as np


def main():

    simname = "sim1"

    # some mesh tags
    id_av = 107
    id_pv = 108
    id_mv = 105
    id_tv = 106

    # contractilities
    sigma_lv = 250.0#300.0
    sigma_rv = 150.0#200.0
    sigma_la = 35.0#50.0
    sigma_ra = 35.0#50.0

    # reads in restart step from the command line
    try: restart_step = int(sys.argv[1])
    except: restart_step = 0

    # numer of heart cycles we want to simulate
    number_of_cycles = 3

    """
    Parameters for input/output
    """
    IO_PARAMS            = {"problem_type"          : "fsi_flow0d",
                            "duplicate_mesh_domains": [[101], [102], [103], [104]],
                            "write_results_every"   : 1,
                            "write_restart_every"   : 500,
                            "indicate_results_by"   : "time",
                            "restart_step"          : restart_step,
                            # where to write the output to
                            "output_path"           : "tmp/",
                            "mesh_domain"           : "input/mesh_domain.xdmf",
                            "mesh_boundary"         : "input/mesh_boundary.xdmf",
                            # fiber data - we need fiber and sheet direction specified, though both are stored in same file
                            "fiber_data"            : ["input/fibers.xdmf", "input/fibers.xdmf"],
                            "mesh_encoding"         : "HDF5",
                            "results_to_write"      : {"solid": ["displacement", "fibers"],
                                                       "fluid": ["velocity", "pressure"],
                                                       "ale": ["aledisplacement"]},
                            "simname"               : simname,
                            "write_counters"        : True,
                            "write_submeshes"       : True,
                            "print_enhanced_info"   : False}

    """
    Parameters for the linear and nonlinear solution schemes
    """
    SOLVER_PARAMS        = {"solve_type"            : "iterative",  # direct, iterative
                            "tol_res"               : 1e-8,
                            "tol_inc"               : 1e-4,
                            # BEGIN: Iterative solver settings
                            "iterative_solver": "fgmres",
                            "petsc_options_ksp"     : {"ksp_gmres_modifiedgramschmidt":True, "ksp_gmres_restart":1500},
                            # outer Block Gauss-Seidel preconditioner - solid, ALE, fluid+0D
                            "block_precond": "BGS_outer",
                            # field-specific preconditioners
                            "precond_fields": [{"prec": "amg", "petsc_options": {"pc_hypre_boomeramg_strong_threshold": 0.7}, "blocks": [0]},  # solid-u
                                               {"prec": "amg", "petsc_options": {"pc_hypre_boomeramg_strong_threshold": 0.7}, "blocks": [4]},  # ale-d
                                               {"prec": {"s3x3": [{"prec": "amg", "petsc_options": {"pc_hypre_boomeramg_strong_threshold": 0.8}},
                                                                  {"prec": "amg", "petsc_options": {"pc_hypre_boomeramg_strong_threshold": 0.4}},
                                                                  {"prec": "direct"}]},
                                               "blocks": [1,2,3]}  # fluid-v,p,LM - Hirschvogel et al., CMAME (2025) preconditioner
                                              ],
                            "tol_lin_rel": 1e-5,
                            "tol_lin_abs": 1e-8,
                            "max_liniter": 1000,
                            "lin_norm_type": "unpreconditioned",
                            "print_liniter_every": 50,
                            # END
                            "subsolver_params"      : {"tol_res" : 1.0e-6, "tol_inc" : 1.0e-6}}

    """
    Parameters for the global time control
    """
    CONTROL_PARAMS       = {"maxtime"               : number_of_cycles * 1.0,
                            "numstep"               : number_of_cycles * 500,
                            "prestress_numstep"     : 5}

    """
    Parameters for the solid mechanics time integration scheme
    """
    TIME_PARAMS_SOLID    = {"timint"                : "genalpha",
                            "rho_inf_genalpha"      : 0.8,
                            "eval_nonlin_terms"     : "trapezoidal"}

    """
    Parameters for the fluid mechanics time integration scheme
    """
    TIME_PARAMS_FLUID    = {"timint"                : "bdf2",
                            "theta_ost"             : 1.0}

    """
    Parameters for the 0D lumped-parameeter model time integration scheme
    """
    TIME_PARAMS_FLOW0D   = {"timint"                : "ost",
                            "theta_ost"             : 0.67,
                            "initial_backwardeuler" : True,
                            "initial_conditions"    : init()}

    MODEL_PARAMS_FLOW0D  = {"modeltype"             : "syspul",
                            "parameters"            : param(),
                            "chamber_models"        : {"lv" : {"type" : "3D_fluid", "num_inflows":0, "num_outflows":1},
                                                       "rv" : {"type" : "3D_fluid", "num_inflows":0, "num_outflows":1},
                                                       "la" : {"type" : "3D_fluid", "num_inflows":5, "num_outflows":0},
                                                       "ra" : {"type" : "3D_fluid", "num_inflows":2, "num_outflows":0}},
                            "valvelaws"             : {"av" : ["smooth_pres_momentum",0.5],  # smooth_pres_momentum, pwlin_pres
                                                       "mv" : ["pwlin_pres"],  # not used
                                                       "pv" : ["smooth_pres_momentum",0.5],  # smooth_pres_momentum, pwlin_pres
                                                       "tv" : ["pwlin_pres"]},  # not used
                            "prescribed_variables"  : {"q_vin_l" : {"flux_monitor" : 0},
                                                       "q_vin_r" : {"flux_monitor" : 1}}}

    """
    Finite element parameters for solid
    """
    FEM_PARAMS_SOLID     = {"order_disp"            : 1,
                            "order_pres"            : 1,
                            "quad_degree"           : 5,
                            "incompressibility"     : "no",
                            # currently, we skip prestress
                            # "prestress_from_file"   : ["<PRESTRESS_DISPLACEMENT.xdmf"],  # compute with prestress_initial_only if not given!
                            "prestress_initial_only": False,
                            "prestress_ptc"         : True,
                            }

    """
    Finite element parameters for fluid
    """
    FEM_PARAMS_FLUID     = {"order_vel"             : 1,
                            "order_pres"            : 1,
                            "quad_degree"           : 5,
                            "stabilization"         : {"types": {"supg": True,
                                                                 "pspg": True,
                                                                 "lsic": True,
                                                                 "cross": True,
                                                                 "reysub": True},
                                                       "stab_params": "dt_vel_visc"},
                            "initial_fluid_pressure": [0.0, 0.0, 0.01, 0.01]}

    """
    Finite element parameters for ALE domain motion
    """
    FEM_PARAMS_ALE       = {"order_disp"            : 1,
                            "quad_degree"           : 5}

    """
    FSI coupling parameters
    """
    COUPLING_PARAMS_FSI  = {"coupling_fsi"          : {"interface": [101,102,103,104]},
                            "fsi_system"            : "neumann_dirichlet",  # neumann_neumann, neumann_dirichlet
                            "fsi_interface_motion"  : "fluid_governed",  # fluid_governed, solid_governed
                            "fsi_kinematic_coupling": "no_slip"}  # no_slip, slip

    """
    Fluid-0D coupling parameters
    """
    COUPLING_PARAMS_FLUID_FLOW0D = {"interfaces"    : [[id_av], [id_pv], [109],[110],[111],[112],[113], [114],[115]],  # order is: lv(av), rv(pv), la(pulvens), ra(sysvens)
                            "coupling_quantity"     : ["pressure"]*9,
                            "variable_quantity"     : ["flux"]*9,
                            "cq_factor"             : [1., 1., -1.,-1.,-1.,-1.,-1., -1.,-1.],  # in-flows negative, out-flows positive! - order is: lv, rv, la, ra
                            "coupling_type"         : "monolithic_lagrange",
                            "print_subiter"         : True}

    """
    Material models for the solid - MAT1-4 relate to left ventricle (LV), right ventricle (RV), left atrium (LA), right atrium (RA)
    """
    MATERIALS_SOLID      = {"MAT1" : {"holzapfelogden_dev": {"a_0": 0.059, "b_0": 8.023, "a_f": 18.472, "b_f": 16.026, "a_s": 2.481, "b_s": 11.120, "a_fs": 0.216, "b_fs": 11.436},
                                      "sussmanbathe_vol" : {"kappa" : 1e3},
                                      "visco_green" : {"eta" : 0.1},
                                      "active_fiber": {"sigma0": sigma_lv, "alpha_max": 15.0, "alpha_min": -20.0, "activation_curve": 1},
                                      "inertia" : {"rho0" : 1.0e-6}, "id": 1},
                            "MAT2" : {"holzapfelogden_dev": {"a_0": 0.059, "b_0": 8.023, "a_f": 18.472, "b_f": 16.026, "a_s": 2.481, "b_s": 11.120, "a_fs": 0.216, "b_fs": 11.436},
                                      "sussmanbathe_vol" : {"kappa" : 1e3},
                                      "visco_green" : {"eta" : 0.1},
                                      "active_fiber": {"sigma0": sigma_rv, "alpha_max": 15.0, "alpha_min": -20.0, "activation_curve": 1},
                                      "inertia" : {"rho0" : 1.0e-6}, "id": 2},
                            "MAT3" : {"exponential_dev" : {"a_0" : 1.502, "b_0" : 6.972},
                                      "sussmanbathe_vol" : {"kappa" : 1e3},
                                      "visco_green" : {"eta" : 0.1},
                                      "active_iso": {"sigma0": sigma_la, "alpha_max": 15.0, "alpha_min": -20.0, "activation_curve": 2},
                                      "inertia" : {"rho0" : 1.0e-6}, "id": 3},
                            "MAT4" : {"exponential_dev" : {"a_0" : 1.502, "b_0" : 6.972},
                                      "sussmanbathe_vol" : {"kappa" : 1e3},
                                      "visco_green" : {"eta" : 0.1},
                                      "active_iso": {"sigma0": sigma_ra, "alpha_max": 15.0, "alpha_min": -20.0, "activation_curve": 2},
                                      "inertia" : {"rho0" : 1.0e-6}, "id": 4}}

    """
    Material models for the solid - MAT1-4 relate to LV, RV, LA, RA fluid region
    """
    MATERIALS_FLUID      = {"MAT1" : {"newtonian" : {"eta" : 4.0e-6}, "inertia" : {"rho" : 1.025e-6}, "id": 101},
                            "MAT2" : {"newtonian" : {"eta" : 4.0e-6}, "inertia" : {"rho" : 1.025e-6}, "id": 102},
                            "MAT3" : {"newtonian" : {"eta" : 4.0e-6}, "inertia" : {"rho" : 1.025e-6}, "id": 103},
                            "MAT4" : {"newtonian" : {"eta" : 4.0e-6}, "inertia" : {"rho" : 1.025e-6}, "id": 104}}

    """
    Material models for the ALE domain motion problem - MAT1-4 relate to LV, RV, LA, RA domain region
    """
    MATERIALS_ALE        = {"MAT1" : {"neohooke" : {"mu" : 1.0, "nu" : 0.1, "scale_det" : True, "scale_exp" : 1.}, "id": 101},
                            "MAT2" : {"neohooke" : {"mu" : 1.0, "nu" : 0.1, "scale_det" : True, "scale_exp" : 1.}, "id": 102},
                            "MAT3" : {"neohooke" : {"mu" : 1.0, "nu" : 0.1, "scale_det" : True, "scale_exp" : 1.}, "id": 103},
                            "MAT4" : {"neohooke" : {"mu" : 1.0, "nu" : 0.1, "scale_det" : True, "scale_exp" : 1.}, "id": 104}}



    # define your load curves here (syntax: tcX refers to curve X, to be used in BC_DICT key "curve" : [X,0,0], or "curve" : X)
    # some examples... up to 20 possible (tc1 until tc20 - feel free to implement more in timeintegration.py --> timecurves function if needed...)
    class time_curves():

        def tc1(self, t):
            tmod = t % param()["T_cycl"]

            K = 5.
            t_contr, t_relax = 0.2, 0.53

            alpha_max = MATERIALS_SOLID["MAT1"]["active_fiber"]["alpha_max"]
            alpha_min = MATERIALS_SOLID["MAT1"]["active_fiber"]["alpha_min"]

            c1 = t_contr + alpha_max/(K*(alpha_max-alpha_min))
            c2 = t_relax - alpha_max/(K*(alpha_max-alpha_min))

            # Diss Hirschvogel eq. 2.101
            return (K*(tmod-c1)+1.)*((K*(tmod-c1)+1.)>0.) - K*(tmod-c1)*((K*(tmod-c1))>0.) - K*(tmod-c2)*((K*(tmod-c2))>0.) + (K*(tmod-c2)-1.)*((K*(tmod-c2)-1.)>0.)

        def tc2(self, t):
            tmod = t % param()["T_cycl"]

            K = 5.
            t_contr, t_relax = 0.0, 0.2

            alpha_max = MATERIALS_SOLID["MAT3"]["active_iso"]["alpha_max"]
            alpha_min = MATERIALS_SOLID["MAT3"]["active_iso"]["alpha_min"]

            c1 = t_contr + alpha_max/(K*(alpha_max-alpha_min))
            c2 = t_relax - alpha_max/(K*(alpha_max-alpha_min))

            # Diss Hirschvogel eq. 2.101
            return (K*(tmod-c1)+1.)*((K*(tmod-c1)+1.)>0.) - K*(tmod-c1)*((K*(tmod-c1))>0.) - K*(tmod-c2)*((K*(tmod-c2))>0.) + (K*(tmod-c2)-1.)*((K*(tmod-c2)-1.)>0.)

        def tc3(self, t):  # left
            return -init()["p_v_l_0"] * t

        def tc4(self, t):  # right
            return -init()["p_v_r_0"] * t


    BC_DICT_SOLID = {
                     # "neumann_prestress": [
                     #        {"id": [101,103], "dir": "normal_ref", "curve": 3, "internal": True},
                     #        {"id": [102,104], "dir": "normal_ref", "curve": 4, "internal": True},
                     #        ],
                     "robin": [{"type": "spring", "id": [1,2,3,4], "dir": "xyz_ref", "stiff": 0.075},  # epi
                               {"type": "dashpot", "id": [1,2,3,4], "dir": "xyz_ref", "visc": 0.005},  # epi
                               {"type": "spring", "id": [16,17], "dir": "xyz_ref", "stiff": 0.5},  # aorta,pulm
                               {"type": "dashpot", "id": [16,17], "dir": "xyz_ref", "visc": 0.0005},  # aorta,pulm
                               {"type": "spring", "id": [18,19,20,21,22,23,24], "dir": "xyz_ref", "stiff": 0.25},  # pulven,sysven
                               {"type": "dashpot", "id": [18,19,20,21,22,23,24], "dir": "xyz_ref", "visc": 0.0005}]  # pulven,sysven
                    }

    BC_DICT_FLUID        = {
                            "robin_valve" : [{"id" : [id_mv], "type" : "dp", "beta_max" : 1e1, "beta_min" : 1e-3, "epsilon" : 1e-6, "dp_monitor_id" : 0}, # MV
                                             {"id" : [id_tv], "type" : "dp", "beta_max" : 1e1, "beta_min" : 1e-3, "epsilon" : 1e-6, "dp_monitor_id" : 1}], # TV

                            # for the moitors - domains are mapped according to duplicate_mesh_domains: 1-[101], 2-[102], 3-[103], 4-[104]
                            "dp_monitor" : [{"id" : [id_mv], "upstream_domain" : 3, "downstream_domain" : 1}, # MV
                                            {"id" : [id_tv], "upstream_domain" : 4, "downstream_domain" : 2}], # TV
                            "flux_monitor" : [{"id" : [id_mv], "on_subdomain" : True, "domain" : 3}, # MV
                                              {"id" : [id_tv], "on_subdomain" : True, "domain" : 4}], # TV
                            "stabilized_neumann" : [{"id" : [id_av,id_pv,109,110,111,112,113,114,115], "beta" : 0.2*1.025e-6, "gamma" : 1.}]
                            }

    BC_DICT_ALE = { }

    # problem setup
    problem = ambit_fe.ambit_main.Ambit(IO_PARAMS,
                                        CONTROL_PARAMS,
                                        [[TIME_PARAMS_SOLID], [TIME_PARAMS_FLUID], TIME_PARAMS_FLOW0D],
                                        SOLVER_PARAMS,
                                        [[FEM_PARAMS_SOLID], [FEM_PARAMS_FLUID], [FEM_PARAMS_ALE]],
                                        [[MATERIALS_SOLID], [MATERIALS_FLUID], [MATERIALS_ALE], MODEL_PARAMS_FLOW0D],
                                        [[BC_DICT_SOLID], [BC_DICT_FLUID], [BC_DICT_ALE]],
                                        time_curves=time_curves(),
                                        coupling_params=[COUPLING_PARAMS_FSI, COUPLING_PARAMS_FLUID_FLOW0D],
                                        )

    # problem solve
    problem.solve_problem()




def init():
    # values in kg-mm-s unit system
    return {
        "Q_v_l_0": 0.0,  # initial left ventricular flux
        "q_vin_l_0": 0.0,  # initial left ventricular in-flow
        "Q_at_l_0": 0.0,  # initial left atrial flux
        "q_vout_l_0": 0.0,  # initial left ventricular out-flow
        "p_ar_sys_0": 9.68378038166,  # initial systemic arterial pressure
        "p_ard_sys_0" : 9.68378038166,  # initial systemic arterial distal pressure
        "q_arp_sys_0" : 0.0,  # initial systemic arterial proximal flux
        "q_ar_sys_0" : 0.0,  # initial systemic arterial flux
        "p_ven_sys_0": 2.13315841434,  # initial systemic venous pressure
        "q_ven_sys_0": 0.0,  # initial systemic venous flux
        "Q_v_r_0": 0.0,  # initial right ventricular flux
        "q_vin_r_0": 0.0,  # initial right ventricular in-flow
        "Q_at_r_0": 0.0,  # initial right atrial flux
        "q_vout_r_0": 0.0,  # initial right ventricular out-flow
        "p_ar_pul_0": 3.22792679389,  # initial pulmonary arterial pressure
        "q_ar_pul_0": 0.0,  # initial pulmonary arterial flux
        "p_ven_pul_0": 1.59986881076,  # initial pulmonary venous pressure
        "q_ven_pul_0": 0.0, # initial pulmonary venous flux
        # initial LM values
        # "p_v_l_0" : 0.3,
        # "p_v_r_0" : 0.2,
        # "p_at_l_0" : 0.3,
        # "p_at_r_0" : 0.2,
        "p_v_l_0" : 0.0,
        "p_v_r_0" : 0.0,
        "p_at_l_0" : 0.0,
        "p_at_r_0" : 0.0,
    }


def param():
    # parameters in kg-mm-s unit system
    R_ar_sys = 120.0e-6  # systemic arterial resistance
    tau_ar_sys = 1.0311433159  # systemic arterial Windkessel time constant
    tau_ar_pul = 0.3  # pulmonary arterial resistance

    # Diss Hirschvogel tab. 2.7
    C_ar_sys = tau_ar_sys / R_ar_sys  # systemic arterial compliance
    Z_ar_sys = R_ar_sys / 20.0  # systemic arterial characteristic impedance
    R_ven_sys = R_ar_sys / 5.0  # systemic venous resistance
    C_ven_sys = 30.0 * C_ar_sys  # systemic venous compliance
    R_ar_pul = R_ar_sys / 8.0  # pulmonary arterial resistance
    C_ar_pul = tau_ar_pul / R_ar_pul  # pulmonary arterial compliance
    R_ven_pul = R_ar_pul  # pulmonary venous resistance
    C_ven_pul = 2.5 * C_ar_pul  # pulmonary venous resistance

    L_ar_sys = 0.667e-6  # systemic arterial inertance
    L_ven_sys = 0.0  # systemic venous inertance
    L_ar_pul = 0.0  # pulmonary arterial inertance
    L_ven_pul = 0.0  # pulmonary venous inertance

    # timings
    t_ed = 0.2  # end-diastolic time
    t_es = 0.53  # end-systolic time
    T_cycl = 1.0  # cardiac cycle time

    # atrial elastances - NOT used here
    E_at_max_l = 2.9e-5  # maximum left atrial elastance
    E_at_min_l = 9.0e-6  # minimum left atrial elastance
    E_at_max_r = 1.8e-5  # maximum right atrial elastance
    E_at_min_r = 8.0e-6  # minimum right atrial elastance
    # ventricular elastances - NOT used here
    E_v_max_l = 30.0e-5  # maximum left ventricular elastance
    E_v_min_l = 12.0e-6  # minimum left ventricular elastance
    E_v_max_r = 20.0e-5  # maximum right ventricular elastance
    E_v_min_r = 10.0e-6  # minimum right ventricular elastance

    return {
        "R_ar_sys": R_ar_sys,
        "C_ar_sys": C_ar_sys,
        "L_ar_sys": L_ar_sys,
        "Z_ar_sys": Z_ar_sys,
        "R_ar_pul": R_ar_pul,
        "C_ar_pul": C_ar_pul,
        "L_ar_pul": L_ar_pul,
        "R_ven_sys": R_ven_sys,
        "C_ven_sys": C_ven_sys,
        "L_ven_sys": L_ven_sys,
        "R_ven_pul": R_ven_pul,
        "C_ven_pul": C_ven_pul,
        "L_ven_pul": L_ven_pul,
        # atrial elastances
        "E_at_max_l": E_at_max_l,
        "E_at_min_l": E_at_min_l,
        "E_at_max_r": E_at_max_r,
        "E_at_min_r": E_at_min_r,
        # ventricular elastances
        "E_v_max_l": E_v_max_l,
        "E_v_min_l": E_v_min_l,
        "E_v_max_r": E_v_max_r,
        "E_v_min_r": E_v_min_r,
        # valve resistances
        "R_vin_l_min": 1.0e-6,  # mitral valve open resistance
        "R_vin_l_max": 1.0e1,  # mitral valve closed resistance
        "R_vout_l_min": 1.0e-6,  # aortic valve open resistance
        "R_vout_l_max": 1.0e1,  # aortic valve closed resistance
        "R_vin_r_min": 1.0e-6,  # tricuspid valve open resistance
        "R_vin_r_max": 1.0e1,  # tricuspid valve closed resistance
        "R_vout_r_min": 1.0e-6,  # pulmonary valve open resistance
        "R_vout_r_max": 1.0e1,  # pulmonary valve closed resistance
        # timings
        "t_ed": t_ed,
        "t_es": t_es,
        "T_cycl": T_cycl,
        # unstressed compartment volumes (only for post-processing, since 0D model is formulated in fluxes = dVolume/dt)
        "V_at_l_u": 5e3,  # unstressed left atrial volume
        "V_at_r_u": 4e3,  # unstressed right atrial volume
        "V_v_l_u": 10e3,  # unstressed left ventricular volume - NOT used here, since from 3D
        "V_v_r_u": 8e3,  # unstressed right ventricular volume - NOT used here, since from 3D
        "V_ar_sys_u": 611e3,  # unstressed systemic arterial volume
        "V_ar_pul_u": 123e3,  # unstressed pulmonary arterial volume
        "V_ven_sys_u": 2596e3,  # unstressed systemic venous volume
        "V_ven_pul_u": 120e3, # unstressed pulmonary venous volume
    }


if __name__ == "__main__":
    main()
