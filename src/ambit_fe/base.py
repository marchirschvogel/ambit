#!/usr/bin/env python3

# Copyright (c) 2019-2026, Dr.-Ing. Marc Hirschvogel
# All rights reserved.

# This source code is licensed under the MIT-style license found in the
# LICENSE file in the root directory of this source tree.

import time, math
import numpy as np
from . import utilities
from . import ioparams

"""
Ambit problem and solver base classes
"""


class problem_base:
    def __init__(self, io_params, ctrl_params, comm=None, comm_sq=None):
        ioparams.check_params_ctrl(ctrl_params)

        self.ctrl_params = ctrl_params
        self.comm = comm
        self.comm_sq = comm_sq

        self.problem_type = io_params["problem_type"]

        self.simname = io_params["simname"]
        self.output_path = io_params["output_path"]

        self.maxtime = ctrl_params["maxtime"]
        if "numstep" in ctrl_params.keys():
            assert "dt" not in ctrl_params.keys()
            self.numstep = ctrl_params["numstep"]
            self.dt = self.maxtime / self.numstep

            self.dts = np.full(self.numstep, self.dt)
            self.times = np.concatenate(([0.0], np.cumsum(self.dts)))
        elif "dt" in ctrl_params.keys():
            assert "numstep" not in ctrl_params.keys()

            dt = ctrl_params["dt"]

            if callable(dt):
                self.dt_func = dt
            else:
                self.dt_func = lambda t, dt=dt: dt

            self.n_retry = 0  # for adaptive stepping

            self.rebuild_time_grid()

        else:
            raise RuntimeError("Need to specify either 'numstep' or 'dt' in time parameters!")

        # step ratios - e.g. needed for BDF2 scheme when step size is not constant
        self.oms = np.ones_like(self.dts)
        self.oms[1:] = self.dts[1:] / self.dts[:-1]
        self.om = self.oms[0]

        self.restart_step = io_params.get("restart_step", 0)

        self.numstep_stop = ctrl_params.get("numstep_stop", self.numstep)

        self.results_to_write = io_params.get("results_to_write", [])

        self.write_initial_fields = io_params.get("write_initial_fields", False)

        self.residual_scale = ctrl_params.get("residual_scale", [])

        self.initial_fields = ctrl_params.get("initial_fields", None)

        self.t_init = 0.0
        if self.restart_step > 0: # needs to be done here already, since problems initialize with t_init...
            # NOTE: We do not want to compute the initial time with "self.restart_step * self.dt",
            # since user might request restart with a different time step size!
            # Hence we read the initial (restart) time from file.
            self.t_init = self.read_step_time(self.restart_step)[1]
            assert np.isclose(self.t_init, self.times[self.restart_step])

        self.have_rom = False

    # routines that should be implemented by derived model problem
    def pre_timestep_routines(self):
        raise RuntimeError("Problem misses function implementation!")

    def read_restart(self):
        raise RuntimeError("Problem misses function implementation!")

    def evaluate_initial(self):
        raise RuntimeError("Problem misses function implementation!")

    def write_output_ini(self):
        raise RuntimeError("Problem misses function implementation!")

    def write_output_pre(self):
        raise RuntimeError("Problem misses function implementation!")

    def evaluate_pre_solve(self, t, N, dt, om=1.0):
        raise RuntimeError("Problem misses function implementation!")

    def evaluate_post_solve(self, t, N):
        raise RuntimeError("Problem misses function implementation!")

    def set_output_state(self, t):
        raise RuntimeError("Problem misses function implementation!")

    def write_output(self, N, t):
        raise RuntimeError("Problem misses function implementation!")

    def update(self):
        raise RuntimeError("Problem misses function implementation!")

    def print_to_screen(self):
        raise RuntimeError("Problem misses function implementation!")

    def induce_state_change(self):
        raise RuntimeError("Problem misses function implementation!")

    def write_restart(self, sname, N):
        raise RuntimeError("Problem misses function implementation!")

    def check_abort(self, t):
        raise RuntimeError("Problem misses function implementation!")

    def destroy(self):
        raise RuntimeError("Problem misses function implementation!")

    def read_step_time(self, rstep):
        restart_data_time = np.loadtxt(self.output_path + "/checkpoint_" + self.simname + "_step_time_" + str(rstep) + ".txt", ndmin=1)
        return restart_data_time

    def scale_residual_list(self, rlist):
        for n in range(len(rlist)):
            rlist[n].scale(self.pbase.residual_scale[n])

    def scale_jacobian_list(self, Klist):
        for n in range(len(Klist)):
            for m in range(len(Klist)):
                if Klist[n][m] is not None:
                    Klist[n][m].scale(self.pbase.residual_scale[n])

    def rebuild_time_grid(self, start_step=1, dt_reduce=1.0, n_reduced=0):
        tol = 100.0 * np.finfo(float).eps * max(1.0, abs(self.maxtime))

        if not 0.0 < dt_reduce <= 1.0:
            raise ValueError("dt_reduce must be in (0, 1].")

        if n_reduced < 0:
            raise ValueError("n_reduced must be nonnegative.")

        if start_step == 1:
            # initial construction of complete time grid
            dts = []
            times = [0.0]

        else:
            # retain accepted time history up to step start_step-1
            dts = self.dts[:start_step-1].tolist()
            times = self.times[:start_step].tolist()

        t = times[-1]
        n = 0

        while self.maxtime - t > tol:
            # nominal timestep
            dt_n = float(self.dt_func(t))

            # apply reduction for n_reduced steps
            if n < n_reduced:
                dt_n *= dt_reduce

            if not np.isfinite(dt_n) or dt_n <= 0.0:
                raise RuntimeError("dt(t) must be finite and positive!")

            remaining = self.maxtime - t

            # final step: land exactly on maxtime
            if dt_n >= remaining - tol:
                dt_n = remaining
                t_new = self.maxtime
            else:
                t_new = math.fsum([*dts, dt_n])

            if t_new <= t:
                raise RuntimeError("Time step is too small to advance time!")

            dts.append(dt_n)
            times.append(t_new)

            t = t_new
            n += 1

        self.dts = np.asarray(dts)
        self.times = np.asarray(times)
        self.numstep = len(self.dts)
        self.numstep_stop = self.numstep

        # timestep ratios, om_N = dt_N / dt_{N-1}
        self.oms = np.ones(self.numstep)
        self.oms[1:] = self.dts[1:] / self.dts[:-1]

        # current timestep
        if start_step <= self.numstep:
            self.dt = self.dts[start_step-1]


class solver_base:
    def __init__(self, problem, solver_params):
        self.pb = problem

        self.solver_params = solver_params

        # print header
        utilities.print_problem(
            self.pb.problem_physics,
            self.pb.pbase.simname,
            self.pb.numdof,
            self.pb.pbase.numstep_stop,
            self.pb.comm,
        )

        # model order reduction stuff
        if self.pb.pbase.have_rom:
            from .mor import mor_main

            self.pb.rom = mor_main.ModelOrderReduction(self.pb.pbrom)
            # prepare reduced-order basis (offline phase): perform Proper Orthogonal Decomposition, or read in pre-computed modes
            self.pb.rom.prepare_rob()
        else:
            self.pb.rom = None

        # read restart information if requested - TODO: Maybe move to evaluate_system_initial, but needs thorough checking!
        self.pb.read_restart(self.pb.pbase.simname, self.pb.pbase.restart_step)
        # update simname
        if self.pb.pbase.restart_step > 0:
            self.pb.pbase.simname += "_r" + str(self.pb.pbase.restart_step)

        self.initialize_nonlinear_solver()

        self.wt, self.ni, self.li = 0.0, 0, 0
        self.wt_, self.ni_, self.li_ = [], [], []

        self.dt_reduce = self.solnln.dt_factor  # for adaptive time stepping
        self.is_adapted = False

    def evaluate_system_initial(self):
        # evaluate old initial state of model
        self.pb.evaluate_initial()

    def evaluate_assemble_system_initial(self, subsolver=None):
        self.evaluate_system_initial()

        self.pb.assemble_residual(self.pb.pbase.t_init, subsolver=None)  # NOTE: subsolver only passed to stiffness eval to get correct sparsity pattern of lm-lm block
        self.pb.assemble_stiffness(self.pb.pbase.t_init, subsolver=subsolver)

        # create ROM matrix structures
        if self.pb.rom:
            self.pb.rom.set_reduced_data_structures_residual(self.pb.r_list, self.pb.r_list_rom)
            self.pb.K_list_tmp = [[None]]
            self.pb.rom.set_reduced_data_structures_matrix(self.pb.K_list, self.pb.K_list_rom, self.pb.K_list_tmp)

    # routines that should be implemented by derived model solver
    def solve_initial_state(self):
        raise RuntimeError("Problem solver misses function implementation!")

    def print_timestep_info(self):
        raise RuntimeError("Problem solver misses function implementation!")

    def solve_nonlinear_problem(self, t, N):
        raise RuntimeError("Problem solver misses function implementation!")

    def solve_problem(self):
        # execute time loop
        self.time_loop()

        # destroy stuff
        self.destroy()

    def time_loop(self):
        self.starttime = time.time()

        # any pre-solve that has to be done (e.g. prestress or consistent initial accelerations)
        self.solve_initial_state()

        # initial mesh data output
        self.pb.write_output_ini()

        # any other output that needs to be written at the beginning (time-invariant fields, e.g. fibers)
        self.pb.write_output_pre()

        utilities.print_sep(self.pb.comm)

        n_adpt = 0

        N = self.pb.pbase.restart_step + 1

        # Ambit main time loop
        while N <= self.pb.pbase.numstep_stop:
            wts = time.time()

            # current time step size and step ratio
            self.pb.pbase.dt = self.pb.pbase.dts[N-1]
            self.pb.pbase.om = self.pb.pbase.oms[N-1]
            # current time
            t = self.pb.pbase.times[N]

            # any info we want to print entering the step
            self.print_step_pre(n_adpt)

            # evaluate any (solution-independent) time curves or other functions
            self.pb.evaluate_pre_solve(t, N, self.pb.pbase.dt, om=self.pb.pbase.om)

            # solve the nonlinear problem
            self.solve_nonlinear_problem(t, N)

            if self.solnln.divcont == "stepsize":
                if any(self.solnln.err):
                    self.adapt_step(t, N)
                    self.is_adapted = True
                    n_adpt = 0
                    continue

            if self.is_adapted:
                n_adpt += 1

            # any post-solve evaluates
            self.pb.evaluate_post_solve(t, N)

            # anything that has to be set prior to writing output
            self.pb.set_output_state(t)

            # write output of solutions
            self.pb.write_output(N, t)

            # update time step - old and new quantities are the same at this point
            self.pb.update()

            # print any post-solution state to screen
            self.pb.print_to_screen()

            # solution time for time step
            wt = time.time() - wts

            # print timestep info
            self.print_timestep_info(N, t, self.pb.pbase.dt, self.pb.pbase.numstep_stop, self.solnln.ni, self.solnln.li, wt)

            # apply any "on-the-fly" changes of model state/parameters
            self.pb.induce_state_change()

            # write restart information if desired
            self.pb.write_restart(self.pb.pbase.simname, N)
            self.write_step_time(N, t)

            # update nonlinear and linear iteration counters
            self.update_counters(wt, N, t)

            # set final step
            self.Nfinal = N - self.pb.pbase.restart_step

            # restore adaption
            if self.solnln.divcont == "stepsize":
                if n_adpt == self.solnln.num_steps_adapt:
                    self.dt_reduce = self.solnln.dt_factor
                    self.pb.pbase.n_retry = 0
                    self.is_adapted, n_adpt = False, 0

            # check any abort criterion
            if self.pb.check_abort(t):
                break

            N += 1

        # print final info
        self.print_final()

    def print_step_pre(self, n_adpt):
        if self.solnln.divcont == "stepsize" and not any(self.solnln.err):
            if self.pb.pbase.n_retry == 0:
                utilities.print_status("Error-adaptive stepping enabled, dt = %.2E, level = %i" % (self.pb.pbase.dt, self.pb.pbase.n_retry), self.pb.comm)
            else:
                utilities.print_status("Error-adaptive stepping enabled, dt = %.2E, level = %i, na: %i / %i" % (self.pb.pbase.dt, self.pb.pbase.n_retry, n_adpt+1, self.solnln.num_steps_adapt), self.pb.comm)

    def adapt_step(self, t, N):
        utilities.print_status("Solver error encountered. Adapting time step with factor %.4f" % (self.solnln.dt_factor), self.pb.comm)

        self.solnln.reset_solver(t)

        self.pb.pbase.n_retry += 1

        if self.pb.pbase.n_retry > self.solnln.stepsize_max_adapt:
            raise RuntimeError("Simulation '%s' finally failed after %i timestep reductions at step %i." % (self.pb.pbase.simname, self.solnln.stepsize_max_adapt, N))

        # reduce failed step and four subsequent steps
        self.pb.pbase.rebuild_time_grid(
            start_step=N,
            dt_reduce=self.dt_reduce,
            n_reduced=self.solnln.num_steps_adapt,
        )

        # update if numstep_stop represents the full simulation
        self.pb.pbase.numstep_stop = self.pb.pbase.numstep

        utilities.print_status("New time step size and planned steps: dt = %.2E, N = %i" % (self.pb.pbase.dt, self.pb.pbase.numstep_stop), self.pb.comm)

        # further reduction on every failure
        self.dt_reduce *= self.solnln.dt_factor

    def print_final(self):
        utilities.print_status(
            "Simulation '%s' complete. Total run time: %.4f s\n"
            % (
                self.pb.pbase.simname,
                time.time() - self.starttime,
            ),
            self.pb.comm,
        )

        utilities.print_status(
            "{:<55s}{:<1.4f}{:<2s}".format("Total solution time of all steps: ", self.wt, " s"),
            self.pb.comm,
        )
        utilities.print_status(
            "{:<55s}{:<1.4f}{:<2s}".format(
                "Average solution time per time step: ",
                self.wt / self.Nfinal,
                " s",
            ),
            self.pb.comm,
        )
        utilities.print_status(
            "{:<55s}{:<1.4f}{:<2s}".format("Maximum solution time of a time step: ", max(self.wt_), " s"),
            self.pb.comm,
        )
        utilities.print_status(" ", self.pb.comm)
        utilities.print_status(
            "{:<55s}{:<1d}".format("Total number of nonlinear iterations: ", self.ni),
            self.pb.comm,
        )
        utilities.print_status(
            "{:<55s}{:<1.1f}".format(
                "Average number of nonlinear iterations per time step: ",
                self.ni / self.Nfinal,
            ),
            self.pb.comm,
        )
        utilities.print_status(
            "{:<55s}{:<1d}".format(
                "Maximum number of nonlinear iterations in a time step: ",
                max(self.ni_),
            ),
            self.pb.comm,
        )

        if self.solnln.solvetype[0] == "iterative":
            utilities.print_status(" ", self.pb.comm)
            utilities.print_status(
                "{:<55s}{:<1d}".format("Total number of linear iterations: ", self.li),
                self.pb.comm,
            )
            utilities.print_status(
                "{:<55s}{:<1.1f}".format(
                    "Average number of linear iterations per time step: ",
                    self.li / self.Nfinal,
                ),
                self.pb.comm,
            )
            utilities.print_status(
                "{:<55s}{:<1d}".format(
                    "Maximum number of linear iterations in a time step: ",
                    max(self.li_),
                ),
                self.pb.comm,
            )
            utilities.print_status(
                "{:<55s}{:<1.1f}".format(
                    "Average number of linear iterations per solve: ",
                    self.li / self.ni,
                ),
                self.pb.comm,
            )
            utilities.print_status(
                "{:<55s}{:<1d}".format(
                    "Maximum number of linear iterations in a solve: ",
                    max(self.solnln.li_s),
                ),
                self.pb.comm,
            )

        if bool(self.solnln.unc_stp):
            times_unconv = " ".join(str(int(x/self.pb.pbase.dt)) for x in self.solnln.unc_stp)
            utilities.print_status(
                "{:<55s}{:<1s}".format(
                    "Steps which did not converge but where continuation was requested: ",
                    times_unconv,
                ),
                self.pb.comm,
            )

        utilities.print_status("-" * 63, self.pb.comm)

    def update_counters(self, wt, N, t):
        self.wt += wt
        self.ni += self.solnln.ni
        self.li += self.solnln.li

        # for determination of max values
        self.wt_.append(wt)
        self.ni_.append(self.solnln.ni)
        self.li_.append(self.solnln.li)

        # write file for counters if requested
        if self.pb.io.write_counters:
            # mode: 'wt' generates new file, 'a' appends to existing one
            if np.isclose(t, self.pb.pbase.dt):
                mode = "wt"
            else:
                mode = "a"

            if self.pb.comm.rank == 0:
                f = open(
                    self.pb.pbase.output_path + "/results_" + self.pb.pbase.simname + "_wt_ni_li_counters.txt",
                    mode,
                )
                f.write("%.16E %.16E %i %i\n" % (t, wt, self.solnln.ni, self.solnln.li))
                f.close()
                # also write time stepping data
                f = open(
                    self.pb.pbase.output_path + "/results_" + self.pb.pbase.simname + "_timestepping_data.txt",
                    mode,
                )
                # time, step size, step ratio, step
                f.write("%.16E %.16E %.16E %i\n" % (t, self.pb.pbase.dt, self.pb.pbase.om, N))
                f.close()

    def write_step_time(self, N, t):
        if (self.pb.io.write_restart_every > 0 and N % self.pb.io.write_restart_every == 0):
            if self.pb.comm.rank == 0:
                f = open(
                    self.pb.pbase.output_path + "/checkpoint_" + self.pb.pbase.simname + "_step_time_" + str(N) + ".txt",
                    "wt",
                )
                f.write("%i %.16E\n" % (N, t))
                f.close()

    def reset_counters(self):
        self.wt, self.ni, self.li = 0.0, 0, 0
        self.wt_, self.ni_, self.li_ = [], [], []

    def destroy(self):
        # destroy problem-specific stuff first
        self.pb.destroy()

        # now destroy the residuals and jacobian vectors and matrices
        for n in range(self.pb.nfields):
            self.pb.r_list[n].destroy()
            for m in range(self.pb.nfields):
                if self.pb.K_list[n][m] is not None:
                    self.pb.K_list[n][m].destroy()

        # destroy ROM-specific ones
        if self.pb.pbase.have_rom:
            if self.pb.rom:
                self.pb.rom.destroy()
                self.pb.pbrom_host.K_list_tmp[0][0].destroy()
                for n in range(self.pb.pbrom_host.nfields):
                    self.pb.pbrom_host.r_list_rom[n].destroy()
                    for m in range(self.pb.pbrom_host.nfields):
                        if self.pb.pbrom_host.K_list_rom[n][m] is not None:
                            self.pb.pbrom_host.K_list_rom[n][m].destroy()

        # destroy solver data structures
        self.solnln.destroy()
        try:
            self.solverprestr.destroy()
        except:
            pass
