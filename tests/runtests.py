#!/usr/bin/env python3

# Copyright (c) 2019-2023, Dr.-Ing. Marc Hirschvogel
# All rights reserved.

# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import subprocess
import time
import argparse

parser = argparse.ArgumentParser()

parser.add_argument(
    "-c", "--category", dest="c", action="store", type=str, default="all"
)  # all, solid, fluid, flow0d, solid_flow0d, fluid_flow0d, fluid_ale_flow0d, solid_constraint, fsi, fsi_flow0d, phasefield, scatra

args = parser.parse_args()

category = args.c

errs = {}

start = time.time()

# make directory for temporary results output
subprocess.call(["mkdir", "-p", "tmp"])


if category == "solid" or category == "all":
    errs["test_solid_mat_uniax_hex_2field 1"] = subprocess.call(
        ["mpiexec", "-n", "1", "python3", "test_solid_mat_uniax_hex_2field.py"]
    )
    errs["test_solid_mat_uniax_hex_2field 2"] = subprocess.call(
        ["mpiexec", "-n", "2", "python3", "test_solid_mat_uniax_hex_2field.py"]
    )

    errs["test_solid_2d_pres 2"] = subprocess.call(["mpiexec", "-n", "2", "python3", "test_solid_2d_pres.py"])

    errs["test_solid_ost_dbc_ramp 1"] = subprocess.call(["mpiexec", "-n", "1", "python3", "test_solid_ost_dbc_ramp.py"])
    errs["test_solid_ost_dbc_ramp 2"] = subprocess.call(["mpiexec", "-n", "2", "python3", "test_solid_ost_dbc_ramp.py"])

    errs["test_solid_robin_genalpha 1"] = subprocess.call(
        ["mpiexec", "-n", "1", "python3", "test_solid_robin_genalpha.py"]
    )
    errs["test_solid_robin_genalpha 2"] = subprocess.call(
        ["mpiexec", "-n", "2", "python3", "test_solid_robin_genalpha.py"]
    )
    errs["test_solid_robin_genalpha 2 restart"] = subprocess.call(
        [
            "mpiexec",
            "-n",
            "2",
            "python3",
            "test_solid_robin_genalpha.py",
            str(8),
        ]
    )

    errs["test_solid_robin_genalpha_amg 2"] = subprocess.call(
        ["mpiexec", "-n", "2", "python3", "test_solid_robin_genalpha_amg.py"]
    )

    errs["test_solid_robin_visco 1"] = subprocess.call(["mpiexec", "-n", "1", "python3", "test_solid_robin_visco.py"])

    errs["test_solid_bodyforce_gravity 1"] = subprocess.call(
        ["mpiexec", "-n", "1", "python3", "test_solid_bodyforce_gravity.py"]
    )
    errs["test_solid_bodyforce_gravity 2"] = subprocess.call(
        ["mpiexec", "-n", "2", "python3", "test_solid_bodyforce_gravity.py"]
    )

    errs["test_solid_robin_static_prestress 1"] = subprocess.call(
        [
            "mpiexec",
            "-n",
            "1",
            "python3",
            "test_solid_robin_static_prestress.py",
        ]
    )
    errs["test_solid_robin_static_prestress 2"] = subprocess.call(
        [
            "mpiexec",
            "-n",
            "2",
            "python3",
            "test_solid_robin_static_prestress.py",
        ]
    )

    errs["test_solid_sphere_inverse 2"] = subprocess.call(
        [
            "mpiexec",
            "-n",
            "2",
            "python3",
            "test_solid_sphere_inverse.py",
        ]
    )

    errs["test_solid_divcont_ptc 2"] = subprocess.call(["mpiexec", "-n", "2", "python3", "test_solid_divcont_ptc.py"])
    errs["test_solid_divcont_stepadapt 2"] = subprocess.call(["mpiexec", "-n", "2", "python3", "test_solid_divcont_stepadapt.py"])

    errs["test_solid_growth_volstressmandel 1"] = subprocess.call(
        [
            "mpiexec",
            "-n",
            "1",
            "python3",
            "test_solid_growth_volstressmandel.py",
        ]
    )
    errs["test_solid_growth_volstressmandel 2"] = subprocess.call(
        [
            "mpiexec",
            "-n",
            "2",
            "python3",
            "test_solid_growth_volstressmandel.py",
        ]
    )

    errs["test_solid_growth_volstressmandel_incomp 1"] = subprocess.call(
        [
            "mpiexec",
            "-n",
            "1",
            "python3",
            "test_solid_growth_volstressmandel_incomp.py",
        ]
    )
    errs["test_solid_growth_volstressmandel_incomp 2"] = subprocess.call(
        [
            "mpiexec",
            "-n",
            "2",
            "python3",
            "test_solid_growth_volstressmandel_incomp.py",
        ]
    )

    errs["test_solid_growth_prescribed_iso_lv 1"] = subprocess.call(
        [
            "mpiexec",
            "-n",
            "1",
            "python3",
            "test_solid_growth_prescribed_iso_lv.py",
        ]
    )
    errs["test_solid_growth_prescribed_iso_lv 3"] = subprocess.call(
        [
            "mpiexec",
            "-n",
            "3",
            "python3",
            "test_solid_growth_prescribed_iso_lv.py",
        ]
    )

    errs["test_solid_growthremodeling_fiberstretch 1"] = subprocess.call(
        [
            "mpiexec",
            "-n",
            "1",
            "python3",
            "test_solid_growthremodeling_fiberstretch.py",
        ]
    )  # only 1 element, cannot run on multiple cores

    errs["test_solid_2dheart_frankstarling 3"] = subprocess.call(
        [
            "mpiexec",
            "-n",
            "3",
            "python3",
            "test_solid_2dheart_frankstarling.py",
        ]
    )
    errs["test_solid_2dheart_frankstarling 3 restart"] = subprocess.call(
        [
            "mpiexec",
            "-n",
            "3",
            "python3",
            "test_solid_2dheart_frankstarling.py",
            str(2),
        ]
    )

    errs["test_solid_membrane 1"] = subprocess.call(["mpiexec", "-n", "1", "python3", "test_solid_membrane.py"])
    errs["test_solid_membrane 2"] = subprocess.call(["mpiexec", "-n", "2", "python3", "test_solid_membrane.py"])

    errs["test_solid_constraint_volume_chamber 1"] = subprocess.call(
        [
            "mpiexec",
            "-n",
            "1",
            "python3",
            "test_solid_constraint_volume_chamber.py",
        ]
    )
    errs["test_solid_constraint_volume_chamber 2"] = subprocess.call(
        [
            "mpiexec",
            "-n",
            "2",
            "python3",
            "test_solid_constraint_volume_chamber.py",
        ]
    )
    errs["test_solid_sphere_poro_darcy 2"] = subprocess.call(
        [
            "mpiexec",
            "-n",
            "2",
            "python3",
            "test_solid_sphere_poro_darcy.py",
        ]
    )
    errs["test_solid_sphere_growth_scatra 2"] = subprocess.call(
        [
            "mpiexec",
            "-n",
            "2",
            "python3",
            "test_solid_sphere_growth_scatra.py",
        ]
    )
    errs["test_solid_sphere_growth_scatra 2 restart"] = subprocess.call(
        [
            "mpiexec",
            "-n",
            "2",
            "python3",
            "test_solid_sphere_growth_scatra.py",
            str(4),
        ]
    )


if category == "fluid" or category == "all":
    errs["test_fluid_nonc_taylorhood_cylinder 1"] = subprocess.call(
        ["mpiexec", "-n", "1", "python3", "test_fluid_nonc_taylorhood_cylinder.py"]
    )
    errs["test_fluid_nonc_taylorhood_cylinder 2"] = subprocess.call(
        ["mpiexec", "-n", "2", "python3", "test_fluid_nonc_taylorhood_cylinder.py"]
    )

    errs["test_fluid_nonc_p1p1_stabr_cylinder 1"] = subprocess.call(
        ["mpiexec", "-n", "1", "python3", "test_fluid_nonc_p1p1_stabr_cylinder.py"]
    )
    errs["test_fluid_nonc_p1p1_stabr_cylinder 3"] = subprocess.call(
        ["mpiexec", "-n", "3", "python3", "test_fluid_nonc_p1p1_stabr_cylinder.py"]
    )

    errs["test_fluid_nonc_p1p1_stabf_cylinder_s2x2 4"] = subprocess.call(
        [
            "mpiexec",
            "-n",
            "4",
            "python3",
            "test_fluid_nonc_p1p1_stabf_cylinder_s2x2.py",
        ]
    )
    errs["test_fluid_nonc_p1p1_stabf_cylinder_s2x2action 4"] = subprocess.call(
        [
            "mpiexec",
            "-n",
            "4",
            "python3",
            "test_fluid_nonc_p1p1_stabf_cylinder_s2x2action.py",
        ]
    )
    errs["test_fluid_nonc_p1p1_stabf_cylinder_gamg 4"] = subprocess.call(
        [
            "mpiexec",
            "-n",
            "4",
            "python3",
            "test_fluid_nonc_p1p1_stabf_cylinder_gamg.py",
        ]
    )
    errs["test_fluid_nonc_p1p1_stabf_cylinder_gasm 4"] = subprocess.call(
        [
            "mpiexec",
            "-n",
            "4",
            "python3",
            "test_fluid_nonc_p1p1_stabf_cylinder_gasm.py",
        ]
    )

    errs["test_fluid_constraint_nonc_p1p1_stabr_cylinder 3"] = subprocess.call(
        [
            "mpiexec",
            "-n",
            "3",
            "python3",
            "test_fluid_constraint_nonc_p1p1_stabr_cylinder.py",
        ]
    )

    errs["test_fluid_nonc_p1p1_stabf_rbvms_pipe_valve 2"] = subprocess.call(
        [
            "mpiexec",
            "-n",
            "2",
            "python3",
            "test_fluid_nonc_p1p1_stabf_rbvms_pipe_valve.py",
        ]
    )

if category == "fluid_ale" or category == "fluid" or category == "all":
    errs["test_fluid_ale_steady_p1p1_stabf_nozzle_rot 2"] = subprocess.call(
        ["mpiexec", "-n", "2", "python3", "test_fluid_ale_steady_p1p1_stabf_nozzle_rot.py"]
    )
    errs["test_fluid_ale_uniform_pressurized 1"] = subprocess.call(
        ["mpiexec", "-n", "1", "python3", "test_fluid_ale_uniform_pressurized.py"]
    )

if category == "fluid_multiphase" or category == "fluid" or category == "all":
    errs["test_fluid_multiphase_bdf2_rising_bubble 2"] = subprocess.call(
        ["mpiexec", "-n", "2", "python3", "test_fluid_multiphase_bdf2_rising_bubble.py"]
    )
    errs["test_fluid_multiphase_bdf2_rising_bubble 2 restart"] = subprocess.call(
        ["mpiexec", "-n", "2", "python3", "test_fluid_multiphase_bdf2_rising_bubble.py", str(4)]
    )
    errs["test_fluid_multiphase_bdf2_rising_bubble_bgs2x2outer 4"] = subprocess.call(
        ["mpiexec", "-n", "4", "python3", "test_fluid_multiphase_bdf2_rising_bubble_bgs2x2outer.py"]
    )
if category == "fluid_ale_multiphase" or category == "fluid_multiphase" or category == "fluid" or category == "all":
    errs["test_fluid_ale_multiphase_sloshing 3"] = subprocess.call(
        ["mpiexec", "-n", "3", "python3", "test_fluid_ale_multiphase_sloshing.py"]
    )
    errs["test_fluid_ale_multiphase_sloshing 3 restart"] = subprocess.call(
        ["mpiexec", "-n", "3", "python3", "test_fluid_ale_multiphase_sloshing.py", str(4)]
    )

if category == "fsi" or category == "all":
    errs["test_fsi_taylorhood_artseg_fluidgov_neumann_neumann 1"] = subprocess.call(
        ["mpiexec", "-n", "1", "python3", "test_fsi_taylorhood_artseg_fluidgov_neumann_neumann.py"]
    )
    errs["test_fsi_taylorhood_artseg_fluidgov_neumann_neumann 3"] = subprocess.call(
        ["mpiexec", "-n", "3", "python3", "test_fsi_taylorhood_artseg_fluidgov_neumann_neumann.py"]
    )

    errs["test_fsi_taylorhood_artseg_fluidgov_neumann_dirichlet 2"] = subprocess.call(
        ["mpiexec", "-n", "2", "python3", "test_fsi_taylorhood_artseg_fluidgov_neumann_dirichlet.py"]
    )

    errs["test_fsi_p1p1_artseg_fluidgov_neumann_neumann 1"] = subprocess.call(
        ["mpiexec", "-n", "1", "python3", "test_fsi_p1p1_artseg_fluidgov_neumann_neumann.py"]
    )
    errs["test_fsi_p1p1_artseg_fluidgov_neumann_neumann 2"] = subprocess.call(
        ["mpiexec", "-n", "2", "python3", "test_fsi_p1p1_artseg_fluidgov_neumann_neumann.py"]
    )
    errs["test_fsi_p1p1_artseg_fluidgov_neumann_neumann 2 restart"] = subprocess.call(
        [
            "mpiexec",
            "-n",
            "2",
            "python3",
            "test_fsi_p1p1_artseg_fluidgov_neumann_neumann.py",
            str(4),
        ]
    )
    errs["test_fsi_p1p1_artseg_fluidgov_neumann_dirichlet 2"] = subprocess.call(
        ["mpiexec", "-n", "2", "python3", "test_fsi_p1p1_artseg_fluidgov_neumann_dirichlet.py"]
    )
    errs["test_fsi_p1p1_tank2d_fluidgov_neumann_neumann_mid 2"] = subprocess.call(
        ["mpiexec", "-n", "1", "python3", "test_fsi_p1p1_tank2d_fluidgov_neumann_neumann_mid.py"]
    )
    errs["test_fsi_p1p1_tank2d_fluidgov_neumann_neumann_end 3"] = subprocess.call(
        ["mpiexec", "-n", "3", "python3", "test_fsi_p1p1_tank2d_fluidgov_neumann_neumann_end.py"]
    )
    errs["test_fsi_p1p1_tank2d_solidgov_neumann_neumann 3"] = subprocess.call(
        ["mpiexec", "-n", "3", "python3", "test_fsi_p1p1_tank2d_solidgov_neumann_neumann.py"]
    )
    errs["test_fsi_p1p1_tank2d_solidgov_neumann_neumann_slip 3"] = subprocess.call(
        ["mpiexec", "-n", "3", "python3", "test_fsi_p1p1_tank2d_solidgov_neumann_neumann_slip.py"]
    )
    errs["test_fsi_p1p1_tank2d_fluidgov_neumann_dirichlet_end 2"] = subprocess.call(
        ["mpiexec", "-n", "1", "python3", "test_fsi_p1p1_tank2d_fluidgov_neumann_dirichlet_end.py"]
    )
    errs["test_fsi_p1p1_tank2d_fluidgov_neumann_dirichlet_mid 3"] = subprocess.call(
        ["mpiexec", "-n", "3", "python3", "test_fsi_p1p1_tank2d_fluidgov_neumann_dirichlet_mid.py"]
    )
    errs["test_fsi_taylorhood_tank2d_fluidgov_neumann_dirichlet_bgs3x3outer-s2x2 4"] = subprocess.call(
        ["mpiexec", "-n", "4", "python3", "test_fsi_taylorhood_tank2d_fluidgov_neumann_dirichlet_bgs3x3outer-s2x2.py"]
    )
    errs["test_fsi_taylorhood_tank2d_fluidgov_neumann_neumann_bgs3x3outer-s3x3 2"] = subprocess.call(
        ["mpiexec", "-n", "2", "python3", "test_fsi_taylorhood_tank2d_fluidgov_neumann_neumann_bgs3x3outer-s3x3.py"]
    )
    errs["test_fsi_p1p1_pipe_valve_fluidgov_neumann_dirichlet 4"] = subprocess.call(
        ["mpiexec", "-n", "4", "python3", "test_fsi_p1p1_pipe_valve_fluidgov_neumann_dirichlet.py"]
    )

if category == "fsi" or category == "fsi_multiphase" or category == "all":
    errs["test_fsi_multiphase_elastocap_refine_fluidgov_neumann_dirichlet 2"] = subprocess.call(
        ["mpiexec", "-n", "1", "python3", "test_fsi_multiphase_elastocap_refine_fluidgov_neumann_dirichlet.py"]
    )
    errs["test_fsi_multiphase_elastocap_refine_fluidgov_neumann_dirichlet 2 restart"] = subprocess.call(
        ["mpiexec", "-n", "1", "python3", "test_fsi_multiphase_elastocap_refine_fluidgov_neumann_dirichlet.py", str(4)]
    )
    errs["test_fsi_multiphase_dambreak_fluidgov_neumann_neumann_bgs4x4-s2x2-s3x3 4"] = subprocess.call(
        ["mpiexec", "-n", "4", "python3", "test_fsi_multiphase_dambreak_fluidgov_neumann_neumann_bgs4x4-s2x2-s3x3.py"]
    )

if category == "fsi_flow0d" or category == "all":
    errs["test_fsi_flow0d_p1p1_artseg_fluidgov_neumann_neumann 2"] = subprocess.call(
        [
            "mpiexec",
            "-n",
            "2",
            "python3",
            "test_fsi_flow0d_p1p1_artseg_fluidgov_neumann_neumann.py",
        ]
    )
    errs["test_fsi_flow0d_p1p1_tank2d_fluidgov_neumann_dirichlet_bgs3x3outer-s3x3 2"] = subprocess.call(
        [
            "mpiexec",
            "-n",
            "2",
            "python3",
            "test_fsi_flow0d_p1p1_tank2d_fluidgov_neumann_dirichlet_bgs3x3outer-s3x3.py",
        ]
    )

if category == "fluid_flow0d" or category == "all":
    errs["test_fluid_flow0d_nonc_taylorhood_cylinder 1"] = subprocess.call(
        [
            "mpiexec",
            "-n",
            "1",
            "python3",
            "test_fluid_flow0d_nonc_taylorhood_cylinder.py",
        ]
    )
    errs["test_fluid_flow0d_nonc_taylorhood_cylinder 3"] = subprocess.call(
        [
            "mpiexec",
            "-n",
            "3",
            "python3",
            "test_fluid_flow0d_nonc_taylorhood_cylinder.py",
        ]
    )
    errs["test_fluid_flow0d_nonc_taylorhood_cylinder_condensed 2"] = subprocess.call(
        [
            "mpiexec",
            "-n",
            "2",
            "python3",
            "test_fluid_flow0d_nonc_taylorhood_cylinder_condensed.py",
        ]
    )
    errs["test_fluid_flow0d_cons_p1p1_stabr_pipe_CRLinoutlink 2"] = subprocess.call(
        [
            "mpiexec",
            "-n",
            "2",
            "python3",
            "test_fluid_flow0d_cons_p1p1_stabr_pipe_CRLinoutlink.py",
        ]
    )
    errs["test_fluid_flow0d_cons_p1p1_stabr_pipe_CRLinoutlink 2 restart"] = subprocess.call(
        [
            "mpiexec",
            "-n",
            "2",
            "python3",
            "test_fluid_flow0d_cons_p1p1_stabr_pipe_CRLinoutlink.py", str(9),
        ]
    )

if category == "fluid_ale_flow0d" or category == "all":
    errs["test_fluid_ale_flow0d_nonc_p1p1_stabr_lalv_syspul_prescribed 4"] = subprocess.call(
        [
            "mpiexec",
            "-n",
            "4",
            "python3",
            "test_fluid_ale_flow0d_nonc_p1p1_stabr_lalv_syspul_prescribed.py",
        ]
    )
    errs["test_fluid_ale_flow0d_cons_p1p1_stabf_lalv_syspul_prescribed 4"] = subprocess.call(
        [
            "mpiexec",
            "-n",
            "4",
            "python3",
            "test_fluid_ale_flow0d_cons_p1p1_stabf_lalv_syspul_prescribed.py",
        ]
    )
    errs["test_fluid_ale_flow0d_taylorhood_nozzle_rot 2"] = subprocess.call(
        [
            "mpiexec",
            "-n",
            "2",
            "python3",
            "test_fluid_ale_flow0d_taylorhood_nozzle_rot.py",
        ]
    )

if category == "flow0d" or category == "all":
    errs["test_flow0d_0dvol_2elwindkessel_n3 1"] = subprocess.call(
        [
            "mpiexec",
            "-n",
            "1",
            "python3",
            "test_flow0d_0dvol_2elwindkessel_n3.py",
        ]
    )

    errs["test_flow0d_0dvol_4elwindkesselLsZ 1"] = subprocess.call(
        [
            "mpiexec",
            "-n",
            "1",
            "python3",
            "test_flow0d_0dvol_4elwindkesselLsZ.py",
        ]
    )
    errs["test_flow0d_0dvol_4elwindkesselLpZ 1"] = subprocess.call(
        [
            "mpiexec",
            "-n",
            "1",
            "python3",
            "test_flow0d_0dvol_4elwindkesselLpZ.py",
        ]
    )

    errs["test_flow0d_0dheart_syspul 1"] = subprocess.call(
        ["mpiexec", "-n", "1", "python3", "test_flow0d_0dheart_syspul.py"]
    )
    errs["test_flow0d_0dheart_syspul 1 restart"] = subprocess.call(
        [
            "mpiexec",
            "-n",
            "1",
            "python3",
            "test_flow0d_0dheart_syspul.py",
            str(450),
        ]
    )  # tests restart from step 450

    errs["test_flow0d_0dheart_syspulcor 1"] = subprocess.call(
        ["mpiexec", "-n", "1", "python3", "test_flow0d_0dheart_syspulcor.py"]
    )
    errs["test_flow0d_0dheart_syspulcap 1"] = subprocess.call(
        ["mpiexec", "-n", "1", "python3", "test_flow0d_0dheart_syspulcap.py"]
    )

    errs["test_flow0d_0dheart_syspulcaprespir_periodic 1"] = subprocess.call(
        [
            "mpiexec",
            "-n",
            "1",
            "python3",
            "test_flow0d_0dheart_syspulcaprespir_periodic.py",
        ]
    )
    errs["test_flow0d_0dheart_syspulcaprespir_periodic 2"] = subprocess.call(
        [
            "mpiexec",
            "-n",
            "2",
            "python3",
            "test_flow0d_0dheart_syspulcaprespir_periodic.py",
        ]
    )

if category == "solid_flow0d" or category == "all":
    errs["test_solid_flow0d_monodir_4elwindkesselLsZ_chamber 1"] = subprocess.call(
        [
            "mpiexec",
            "-n",
            "1",
            "python3",
            "test_solid_flow0d_monodir_4elwindkesselLsZ_chamber.py",
        ]
    )
    errs["test_solid_flow0d_monodir_4elwindkesselLsZ_chamber 2"] = subprocess.call(
        [
            "mpiexec",
            "-n",
            "2",
            "python3",
            "test_solid_flow0d_monodir_4elwindkesselLsZ_chamber.py",
        ]
    )

    errs["test_solid_flow0d_monodir_4elwindkesselLsZ_chamber_bgs2x2 2"] = subprocess.call(
        [
            "mpiexec",
            "-n",
            "2",
            "python3",
            "test_solid_flow0d_monodir_4elwindkesselLsZ_chamber_bgs2x2.py",
        ]
    )
    errs["test_solid_flow0d_monodir_4elwindkesselLsZ_chamber_bgs2x2fieldsplit 2"] = subprocess.call(
        [
            "mpiexec",
            "-n",
            "2",
            "python3",
            "test_solid_flow0d_monodir_4elwindkesselLsZ_chamber_bgs2x2fieldsplit.py",
        ]
    )

    errs["test_solid_flow0d_monodir2field_4elwindkesselLpZ_chamber 1"] = subprocess.call(
        [
            "mpiexec",
            "-n",
            "1",
            "python3",
            "test_solid_flow0d_monodir2field_4elwindkesselLpZ_chamber.py",
        ]
    )
    errs["test_solid_flow0d_monodir2field_4elwindkesselLpZ_chamber 2"] = subprocess.call(
        [
            "mpiexec",
            "-n",
            "2",
            "python3",
            "test_solid_flow0d_monodir2field_4elwindkesselLpZ_chamber.py",
        ]
    )

    errs["test_solid_flow0d_monolagr2field_2elwindkessel_chamber 1"] = subprocess.call(
        [
            "mpiexec",
            "-n",
            "1",
            "python3",
            "test_solid_flow0d_monolagr2field_2elwindkessel_chamber.py",
        ]
    )
    errs["test_solid_flow0d_monolagr2field_2elwindkessel_chamber 2"] = subprocess.call(
        [
            "mpiexec",
            "-n",
            "2",
            "python3",
            "test_solid_flow0d_monolagr2field_2elwindkessel_chamber.py",
        ]
    )

    errs["test_solid_flow0d_monolagr_CRLinoutlink_chambers 2"] = subprocess.call(
        [
            "mpiexec",
            "-n",
            "2",
            "python3",
            "test_solid_flow0d_monolagr_CRLinoutlink_chambers.py",
        ]
    )

    errs["test_solid_flow0d_monodir_syspul_2dheart_prestress 1"] = subprocess.call(
        [
            "mpiexec",
            "-n",
            "1",
            "python3",
            "test_solid_flow0d_monodir_syspul_2dheart_prestress.py",
        ]
    )
    errs["test_solid_flow0d_monodir_syspul_2dheart_prestress 3"] = subprocess.call(
        [
            "mpiexec",
            "-n",
            "3",
            "python3",
            "test_solid_flow0d_monodir_syspul_2dheart_prestress.py",
        ]
    )
    errs["test_solid_flow0d_monodir_syspul_2dheart_prestress 3 restart"] = subprocess.call(
        [
            "mpiexec",
            "-n",
            "3",
            "python3",
            "test_solid_flow0d_monodir_syspul_2dheart_prestress.py",
            str(3),
        ]
    )  # tests restart from step 3

    errs["test_solid_flow0d_monodir_flux_syspulcap_3Dheart_s2x2 2"] = subprocess.call(
        [
            "mpiexec",
            "-n",
            "2",
            "python3",
            "test_solid_flow0d_monodir_flux_syspulcap_3Dheart_s2x2.py",
        ]
    )

    errs["test_solid_flow0d_monodir2field_flux_syspulcap_3Dheart_s3x3 4"] = subprocess.call(
        [
            "mpiexec",
            "-n",
            "4",
            "python3",
            "test_solid_flow0d_monodir2field_flux_syspulcap_3Dheart_s3x3.py",
        ]
    )

    errs["test_solid_flow0d_monodir_syspulcor_2dheart_rom 1"] = subprocess.call(
        [
            "mpiexec",
            "-n",
            "1",
            "python3",
            "test_solid_flow0d_monodir_syspulcor_2dheart_rom.py",
        ]
    )
    errs["test_solid_flow0d_monodir_syspulcor_2dheart_rom 3"] = subprocess.call(
        [
            "mpiexec",
            "-n",
            "3",
            "python3",
            "test_solid_flow0d_monodir_syspulcor_2dheart_rom.py",
        ]
    )

    errs["test_solid_flow0d_periodicref_syspul_lvchamber 1"] = subprocess.call(
        [
            "mpiexec",
            "-n",
            "1",
            "python3",
            "test_solid_flow0d_periodicref_syspul_lvchamber.py",
        ]
    )
    # errs["test_solid_flow0d_periodicref_syspul_lvchamber 1 restart"] = subprocess.call(
    #     [
    #         "mpiexec",
    #         "-n",
    #         "1",
    #         "python3",
    #         "test_solid_flow0d_periodicref_syspul_lvchamber.py",
    #         str(50),
    #         str(0),
    #     ]
    # )  # TODO: Fix restarts (inner and outer loop)!


if category == "frsi" or category == "all":
    errs["test_frsi_artseg_prefile 1"] = subprocess.call(
        ["mpiexec", "-n", "1", "python3", "test_frsi_artseg_prefile.py"]
    )
    errs["test_frsi_artseg_prefile 2"] = subprocess.call(
        ["mpiexec", "-n", "2", "python3", "test_frsi_artseg_prefile.py"]
    )
    errs["test_frsi_artseg_prestress 3"] = subprocess.call(
        ["mpiexec", "-n", "3", "python3", "test_frsi_artseg_prestress.py"]
    )
    errs["test_frsi_artseg_prefile_partitioned_s3x3 4"] = subprocess.call(
        [
            "mpiexec",
            "-n",
            "4",
            "python3",
            "test_frsi_artseg_prefile_partitioned_s3x3.py",
        ]
    )

    errs["test_frsi_artseg_modepartitionunity 1"] = subprocess.call(
        [
            "mpiexec",
            "-n",
            "1",
            "python3",
            "test_frsi_artseg_modepartitionunity.py",
        ]
    )
    errs["test_frsi_artseg_modepartitionunity 2"] = subprocess.call(
        [
            "mpiexec",
            "-n",
            "2",
            "python3",
            "test_frsi_artseg_modepartitionunity.py",
        ]
    )
    errs["test_frsi_artseg_modepartitionunity 2 restart"] = subprocess.call(
        [
            "mpiexec",
            "-n",
            "2",
            "python3",
            "test_frsi_artseg_modepartitionunity.py",
            str(2),
        ]
    )

    errs["test_frsi_artseg_prefile_bgs2x2outer-s3x3 3"] = subprocess.call(
        [
            "mpiexec",
            "-n",
            "3",
            "python3",
            "test_frsi_artseg_prefile_bgs2x2outer-s3x3.py",
        ]
    )

    errs["test_frsi_blocks_active 2"] = subprocess.call(["mpiexec", "-n", "2", "python3", "test_frsi_blocks_active.py"])

    errs["test_frsi_artseg_constraint 2"] = subprocess.call(
        ["mpiexec", "-n", "2", "python3", "test_frsi_artseg_constraint.py"]
    )

if category == "ale" or category == "all":
    errs["test_ale_linelast 1"] = subprocess.call(["mpiexec", "-n", "1", "python3", "test_ale_linelast.py"])
    errs["test_ale_linelast 2"] = subprocess.call(["mpiexec", "-n", "2", "python3", "test_ale_linelast.py"])
    errs["test_ale_oscillating_box_prescribed 2"] = subprocess.call(["mpiexec", "-n", "2", "python3", "test_ale_oscillating_box_prescribed.py"])

if category == "phasefield" or category == "all":
    errs["test_phasefield_cahnhilliard_square 1"] = subprocess.call(["mpiexec", "-n", "1", "python3", "test_phasefield_cahnhilliard_square.py"])
    errs["test_phasefield_cahnhilliard_square 2"] = subprocess.call(["mpiexec", "-n", "2", "python3", "test_phasefield_cahnhilliard_square.py"])
    errs["test_phasefield_cahnhilliard_square 2 restart"] = subprocess.call(["mpiexec", "-n", "2", "python3", "test_phasefield_cahnhilliard_square.py", str(3)])

if category == "scatra" or category == "all":
    errs["test_scatra 2"] = subprocess.call(["mpiexec", "-n", "2", "python3", "test_scatra.py"])
    errs["test_scatra 2 restart"] = subprocess.call(["mpiexec", "-n", "2", "python3", "test_scatra.py", str(8)])

err = 0
for e in range(len(errs)):
    if list(errs.values())[e] != 0:
        err += 1

print("\nSummary:")
print("========")
for e in range(len(errs)):
    if list(errs.values())[e] == 0:
        print("{:<75s}{:<18s}".format(list(errs.keys())[e], "status: passed :-)"))
    else:
        print("{:<75s}{:<18s}".format(list(errs.keys())[e], "status: FAILED !!!!!!"))

if err == 0:
    print("\n##################################")
    print("All tests passed successfully! :-)")
    print("##################################\n")
else:
    print("\n##################################")
    print("%i tests failed!!!" % (err))
    print("##################################\n")

print("Total runtime for tests: %.4f s (= %.2f min)" % (time.time() - start, (time.time() - start) / 60.0))
