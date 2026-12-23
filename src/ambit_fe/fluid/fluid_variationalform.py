#!/usr/bin/env python3

# Copyright (c) 2019-2026, Dr.-Ing. Marc Hirschvogel
# All rights reserved.

# This source code is licensed under the MIT-style license found in the
# LICENSE file in the root directory of this source tree.

import ufl
from ..variationalform import variationalform_base

"""
Fluid mechanics variational forms class
Principle of Virtual Power
\delta \mathcal{P} = \delta \mathcal{P}_{\mathrm{kin}} + \delta \mathcal{P}_{\mathrm{int}} - \delta \mathcal{P}_{\mathrm{ext}} = 0, \quad \forall \; \delta\boldsymbol{v}
"""

class variationalform(variationalform_base):
    def __init__(
        self,
        tstfncs=None,
        trlfncs=None,
        n0=None,
        x_ref=None,
        formulation=None,
        ro0=None,
    ):
        self.var_v = tstfncs[0]
        self.var_p = tstfncs[1]
        variationalform_base.__init__(self, tstfncs=tstfncs, n0=n0, x_ref=x_ref, ro0=ro0)
        self.momentum_formulation, self.continuity_formulation, self.discr_cons = formulation[0], formulation[1], formulation[2]
        self.I = ufl.Identity(len(self.var_v))

    # Kinetic virtual power \delta \mathcal{P}_{\mathrm{kin}}
    def deltaW_kin_navierstokes_transient(self, amom, v, rho, rhodot, ddomain, w=None, F=None, chi=None):
        rho_ = self.get_density(rho, chi=chi)
        # standard Eulerian fluid
        if self.momentum_formulation == "advective":
            assert(chi is None)
            """ TeX:
            \int\limits_{\mathit{\Omega}} \rho \left(\frac{\partial\boldsymbol{v}}{\partial t} + (\nabla\boldsymbol{v})\boldsymbol{v}\right) \cdot \delta\boldsymbol{v} \,\mathrm{d}V
            """
            return ufl.dot(amom + rho_*ufl.grad(v) * v, self.var_v) * ddomain
        elif self.momentum_formulation == "conservative":
            """ TeX:
            \int\limits_{\mathit{\Omega}} \left(\frac{\partial(\rho\boldsymbol{v})}{\partial t} + \nabla\cdot(\rho(\boldsymbol{v}\otimes\boldsymbol{v}))\right) \cdot \delta\boldsymbol{v} \,\mathrm{d}V
            """
            return ufl.dot(amom + ufl.div(rho_*ufl.outer(v, v)), self.var_v) * ddomain
        elif self.momentum_formulation == "energy_split":
            """ TeX:
            \int\limits_{\mathit{\Omega}} \left(\frac{1}{2}\boldsymbol{v}\frac{\partial\rho}{\partial t} + \rho\frac{\partial\boldsymbol{v}}{\partial t} + \frac{1}{2}\boldsymbol{v}\nabla\cdot(\rho\boldsymbol{v}) + \rho(\nabla\boldsymbol{v})\boldsymbol{v}\right) \cdot \delta\boldsymbol{v} \,\mathrm{d}V
            """
            fac = -0.5 if self.discr_cons else 0.5
            return ufl.dot(fac*v*rhodot + amom + 0.5*v*ufl.div(rho_*v) + rho_*ufl.grad(v) * v, self.var_v) * ddomain
        elif self.momentum_formulation == "energy_split_skewsym":
            """ TeX:
            \int\limits_{\mathit{\Omega}} \left(\left(\frac{1}{2}\boldsymbol{v}\frac{\partial\rho}{\partial t} + \rho\frac{\partial\boldsymbol{v}}{\partial t}\right) \cdot \delta\boldsymbol{v} + \frac{1}{2}\nabla\boldsymbol{v} : \rho(\delta\boldsymbol{v}\otimes\boldsymbol{v}) - \frac{1}{2}\nabla\delta\boldsymbol{v} : \rho(\boldsymbol{v}\otimes\boldsymbol{v})\right)\mathrm{d}V
            """
            fac = -0.5 if self.discr_cons else 0.5
            return (ufl.dot(fac*v*rhodot + amom, self.var_v) + 0.5*ufl.inner(ufl.grad(v), rho_*ufl.outer(self.var_v, v)) - 0.5*ufl.inner(ufl.grad(self.var_v), rho_*ufl.outer(v, v))) * ddomain
        else:
            raise ValueError("Unknown fluid momentum formulation! Choose either 'advective', 'conservative', or 'energy_split'.")

    def deltaW_kin_navierstokes_steady(self, v, rho, ddomain, F=None, chi=None):
        rho_ = self.get_density(rho, chi=chi)
        if self.momentum_formulation == "advective":
            assert(chi is None)
            """ TeX:
            \int\limits_{\mathit{\Omega}} \rho (\nabla\boldsymbol{v})\boldsymbol{v} \cdot \delta\boldsymbol{v} \,\mathrm{d}V
            """
            return rho_ * ufl.dot(ufl.grad(v) * v, self.var_v) * ddomain
        elif self.momentum_formulation == "conservative":
            """ TeX:
            \int\limits_{\mathit{\Omega}} \nabla\cdot(\rho(\boldsymbol{v}\otimes\boldsymbol{v})) \cdot \delta\boldsymbol{v} \,\mathrm{d}V
            """
            return ufl.dot(ufl.div(rho_*ufl.outer(v, v)), self.var_v) * ddomain
        else:
            raise ValueError("Unknown fluid momentum formulation! Choose either 'advective', 'conservative', or 'energy_split'.")

    def deltaW_kin_stokes_transient(self, amom, v, rho, ddomain, w=None, F=None, chi=None):
        """ TeX:
        \int\limits_{\mathit{\Omega}} \rho \frac{\partial\boldsymbol{v}}{\partial t} \cdot \delta\boldsymbol{v} \,\mathrm{d}V
        """
        return ufl.dot(amom, self.var_v) * ddomain

    # Internal virtual power \delta \mathcal{P}_{\mathrm{int}}
    def deltaW_int(self, sig, ddomain, F=None):
        """ TeX:
        \int\limits_{\mathit{\Omega}}\boldsymbol{\sigma} : \nabla\delta\boldsymbol{v}\,\mathrm{d}V
        """
        return ufl.inner(sig, ufl.grad(self.var_v)) * ddomain

    # conservation of mass
    def deltaW_int_pres(self, v, var_p, ddomain, rho=None, w=None, F=None, chi=None, rhodot=None):
        rho_ = self.get_density(rho, chi=chi)
        if self.continuity_formulation == "advective":
            """ TeX:
            \int\limits_{\mathit{\Omega}}\left(\frac{\partial\rho}{\partial t} + \nabla\rho\cdot\boldsymbol{v} + \rho\nabla\cdot\boldsymbol{v}\right)\delta p\,\mathrm{d}V = 0
            """
            return (rhodot + ufl.dot(ufl.grad(rho_), v) + rho_*ufl.div(v)) * var_p * ddomain
        elif self.continuity_formulation == "conservative":
            """ TeX:
            \int\limits_{\mathit{\Omega}}\left(\frac{\partial\rho}{\partial t} + \nabla\cdot(\rho\boldsymbol{v})\right)\delta p \,\mathrm{d}V = 0
            """
            return (rhodot + ufl.div(rho_*v)) * var_p * ddomain
        elif self.continuity_formulation=="reduced":
            """ TeX:
            \int\limits_{\mathit{\Omega}}(\nabla\cdot\boldsymbol{v}\,\delta p)\,\mathrm{d}V = 0
            """
            return ufl.div(v) * var_p * ddomain
        else:
            raise ValueError("Unknown fluid continuity formulation! Choose either 'advective', 'conservative', or 'reduced'.")

    # CH-NS part for reduced mass formulation
    def deltaW_int_pres_reduced_ch(self, alpha, Jflux, var_p, ddomain, F=None):
        """ TeX:
        \int\limits_{\mathit{\Omega}}(\alpha\,\boldsymbol{J}\cdot\nabla\delta p)\,\mathrm{d}V = 0
        """
        return ufl.inner(alpha*Jflux, ufl.grad(var_p)) * ddomain

    def res_v_strong_navierstokes_transient(self, amom, v, rho, rhodot, sig, fsource, w=None, F=None, chi=None):
        return self.f_inert_strong_navierstokes_transient(amom, v, rho, rhodot, w=w, F=F, chi=chi) - self.f_stress_strong(sig, F=F) - fsource

    def res_v_strong_navierstokes_steady(self, v, rho, sig, fsource, w=None, F=None, chi=None):
        return self.f_inert_strong_navierstokes_steady(v, rho, w=w, F=F, chi=chi) - self.f_stress_strong(sig, F=F) - fsource

    def res_v_strong_stokes_transient(self, amom, v, rho, sig, fsource, w=None, F=None, chi=None):
        return self.f_inert_strong_stokes_transient(amom, rho, chi=chi) - self.f_stress_strong(sig, F=F) - fsource

    def res_v_strong_stokes_steady(self, rho, sig, fsource, F=None):
        return -self.f_stress_strong(sig, F=F) - fsource

    def f_inert_strong_navierstokes_transient(self, amom, v, rho, rhodot, w=None, F=None, chi=None):
        rho_ = self.get_density(rho, chi=chi)
        if self.momentum_formulation == "advective":
            assert(chi is None)
            return amom + rho_*ufl.grad(v) * v
        elif self.momentum_formulation == "conservative":
            return amom + ufl.div(rho_*ufl.outer(v, v))
        elif self.momentum_formulation == "energy_split" or self.momentum_formulation == "energy_split_skewsym":
            fac = -0.5 if self.discr_cons else 0.5
            return fac*v*rhodot + amom + 0.5*v*ufl.div(rho_*v) + rho_*ufl.grad(v) * v
        else:
            raise ValueError("Unknown fluid momentum formulation! Choose either 'advective', 'conservative', or 'energy_split'.")

    def f_inert_strong_navierstokes_steady(self, v, rho, w=None, F=None, chi=None):
        rho_ = self.get_density(rho, chi=chi)
        if self.momentum_formulation == "advective":
            assert(chi is None)
            return rho_ * (ufl.grad(v) * v)
        elif self.momentum_formulation == "conservative":
            return ufl.div(rho_*ufl.outer(v, v))
        elif self.momentum_formulation == "energy_split" or self.momentum_formulation == "energy_split_skewsym":
            return 0.5*v*ufl.div(rho_*v) + rho_*ufl.grad(v) * v
        else:
            raise ValueError("Unknown fluid momentum formulation! Choose either 'advective', 'conservative', or 'energy_split'.")

    def f_inert_strong_stokes_transient(self, amom, rho, chi=None):
        return amom

    def f_stress_strong(self, sig, F=None):
        return ufl.div(sig)

    def f_gradp_strong(self, p, F=None):
        return ufl.grad(p)

    def res_p_strong(self, v, rho, w=None, F=None, chi=None, rhodot=None):
        rho_ = self.get_density(rho, chi=chi)
        if self.continuity_formulation == "advective":
            return rhodot + ufl.dot(ufl.grad(rho_), v) + rho_*ufl.div(v)
        elif self.continuity_formulation == "conservative":
            return rhodot + ufl.div(rho_*v)
        elif self.continuity_formulation=="reduced":
            return ufl.div(v)
        else:
            raise ValueError("Unknown fluid continuity formulation! Choose either 'advective', 'conservative', or 'reduced'.")

    def res_p_strong_reduced_ch(self, alpha, Jflux, F=None):
        return ufl.div(alpha*Jflux)

    # stabilized Neumann BC - Esmaily Moghadam et al. 2011
    def deltaW_ext_stabilized_neumann(self, v, beta, dboundary, w=None, F=None):
        vn = ufl.dot(v, self.n0)
        return beta * (ufl.min_value(vn, 0.0) * ufl.dot(v, self.var_v) * dboundary)

    # mod. stabilized Neumann BC
    def deltaW_ext_stabilized_neumann_mod(self, v, beta, gamma, dboundary, w=None, F=None):
        vn = ufl.dot(v, self.n0)
        return beta * (
            (vn**2.0) / (vn**2.0 + 0.01 * gamma**2.0) * ufl.min_value(vn, 0.0) * ufl.dot(v, self.var_v) * dboundary
        )  # version from Esmaily Moghadam et al. 2011 if gamma = 0

    # Robin condition for valve, over internal surface
    def deltaW_ext_robin_valve(self, v, beta, dboundary, fcts="+", w=None, F=None):
        return (-(beta * ufl.dot(v, self.var_v)))(fcts) * dboundary

    def deltaW_ext_robin_valve_deriv_visc(self, v, dboundary, fcts="+", w=None, F=None):
        return (-(ufl.dot(v, self.var_v)))(fcts) * dboundary

    # Robin condition for valve, over internal surface - normal direction
    def deltaW_ext_robin_valve_normal_ref(self, v, beta, dboundary, fcts="+", w=None, F=None):
        return (-(beta * ufl.dot(ufl.outer(self.n0, self.n0) * v, self.var_v)))(fcts) * dboundary

    ### SUPG/PSPG stabilization - cf. Tezduyar and Osawa (2000), "Finite element stabilization parameters computed from element matrices and vectors"
    def stab_supg(
        self,
        sc,
        v,
        tstfnc_v,
        res_v_strong,
        tau_m,
        ddomain,
        w=None,
        F=None,
        symmetric=False,
    ):
        if symmetric:  # modification to make the effective stress symmetric - experimental, use with care...
            return sc * ufl.dot(tau_m * ufl.sym(ufl.grad(tstfnc_v)) * v, res_v_strong) * ddomain
        else:
            return sc * ufl.dot(tau_m * ufl.grad(tstfnc_v) * v, res_v_strong) * ddomain

    def stab_pspg(self, sc, tstfnc_p, res_v_strong, tau_m, rho, ddomain, F=None, chi=None):
        if self.continuity_formulation=="conservative" or self.continuity_formulation=="advective":
            return sc * ufl.dot(tau_m * ufl.grad(tstfnc_p), res_v_strong) * ddomain
        elif self.continuity_formulation=="reduced":
            rho_ = sum(rho) / len(rho)
            return sc * (1.0/rho_)*ufl.dot(tau_m * ufl.grad(tstfnc_p), res_v_strong) * ddomain
        else:
            raise ValueError("Unknown fluid continuity formulation!")

    def stab_lsic(self, sc, tstfnc_v, res_p_strong, tau_c, rho, ddomain, F=None, chi=None, rp="full"):
        if self.continuity_formulation=="conservative" or self.continuity_formulation=="advective":
            return sc * tau_c * ufl.div(tstfnc_v) * res_p_strong * ddomain
        elif self.continuity_formulation=="reduced":
            if rp=="full_conequiv": rho_ = sum(rho) / len(rho)
            else: rho_ = self.get_density(rho, chi=chi)
            return sc * tau_c * ufl.div(tstfnc_v) * rho_ * res_p_strong * ddomain
        else:
            raise ValueError("Unknown fluid continuity formulation!")

    def stab_lsic_reduced_ch(self, sc, tstfnc_p, M, res_c, tau_c, rho, ddomain, F=None, chi=None, rp="full"):
        assert(self.continuity_formulation=="reduced")
        if rp=="full_conequiv": rho_ = sum(rho) / len(rho)
        else: rho_ = self.get_density(rho, chi=chi)
        return sc * alpha**2. * tau_c * ufl.div(M * ufl.grad(tstfnc_p)) * rho_ * res_c * ddomain

    # cross-stress from RBVMS stabilization
    def stab_cross(
        self,
        sc,
        v,
        tstfnc_v,
        res_v_strong,
        tau_m,
        ddomain,
        w=None,
        F=None,
        chi=None,
    ):
        if self.momentum_formulation == "energy_split_skewsym":
            return sc * 0.5 * tau_m * (ufl.inner(ufl.grad(tstfnc_v), ufl.outer(v, res_v_strong)) - ufl.inner(ufl.grad(v), ufl.outer(tstfnc_v, res_v_strong))) * ddomain
        else:
            return sc * ufl.inner(tau_m * ufl.grad(tstfnc_v), ufl.outer(v, res_v_strong)) * ddomain

    # Reynolds subgrid stress from RBVMS stabilization
    def stab_reysub(
        self,
        sc,
        rho,
        tstfnc_v,
        res_v_strong,
        tau_m,
        ddomain,
        w=None,
        F=None,
        chi=None,
    ):
        rho_ = self.get_density(rho, chi=chi)
        return -sc * tau_m**2.0 / (rho_) * ufl.inner(ufl.grad(tstfnc_v), ufl.outer(res_v_strong, res_v_strong)) * ddomain

    def stab_cip(self, sc, tau_cip, rho, p, tstfnc_p, dboundary, F=None, chi=None):
        rho_ = self.get_density(rho, chi=chi)
        if self.continuity_formulation=="conservative" or self.continuity_formulation=="advective":
            rho_bar = sum(rho) / len(rho)
            return sc * ufl.avg(rho_bar*tau_cip/rho_) * ufl.jump(ufl.grad(p), self.n0) * ufl.jump(ufl.grad(tstfnc_p), self.n0) * dboundary
        elif self.continuity_formulation=="reduced":
            return sc * ufl.avg(tau_cip/rho_) * ufl.jump(ufl.grad(p), self.n0) * ufl.jump(ufl.grad(tstfnc_p), self.n0) * dboundary
        else:
            raise ValueError("Unknown fluid continuity formulation!")

    def acc_momentum_dt(self, a, v, rho, w=None, F=None, phi=None, chi=None, phidot=None):
        rho_ = self.get_density(rho, chi=chi)
        if self.momentum_formulation == "advective":
            assert(phi is None)
            return rho_*a
        elif self.momentum_formulation == "conservative":
            rhodot_ = self.drho_dt(rho, w=w, F=F, phi=phi, chi=chi, phidot=phidot)
            return rhodot_*v + rho_*a
        elif self.momentum_formulation == "energy_split" or self.momentum_formulation == "energy_split_skewsym":
            return rho_*a
        else:
            raise ValueError("Unknown fluid momentum formulation! Choose either 'advective', 'conservative', or 'energy_split'.")

    def drho_dt(self, rho, w=None, F=None, phi=None, chi=None, phidot=None, frm=None):
        rho_ = self.get_density(rho, chi=chi)
        if phi is not None:
            return ufl.diff(rho_,phi) * phidot
        else:
            return ufl.as_ufl(0)

    def dJ_dt(self, w=None, F=None):
        return ufl.as_ufl(0)

    ### Flux coupling conditions

    # flux
    # TeX: \int\limits_{\mathit{\Gamma}} \boldsymbol{n}\cdot\boldsymbol{v}\,\mathrm{d}A
    def flux(self, v, dboundary, w=None, F=None, fcts=None, n0sub=None):
        if n0sub is None:
            n0 = self.n0
        else:
            n0 = n0sub  # for flux on submesh, we need the submesh normal
        if fcts is None:
            return ufl.dot(n0, v) * dboundary
        else:
            return (ufl.dot(n0, v))(fcts) * dboundary

    # capillary force in multiphase flow
    def capillary_force(self, phi, mu, ddomain, F=None, return_type="weak"):
        """ TeX:
        \int\limits_{\mathit{\Omega}}\phi\nabla\mu \cdot \delta\boldsymbol{v} \,\mathrm{d}V
        """
        cap = phi * ufl.grad(mu)
        if return_type=="weak":
            return ufl.dot(cap, self.var_v) * ddomain
        elif return_type=="strong":
            return cap
        else:
            raise ValueError("Unknown return type.")

    # Generalized form of Korteweg stress in multiphase flow
    def korteweg_stress(self, phi, mu, psi, kappa, ddomain, F=None, return_type="weak"):
        """ TeX:
        \int\limits_{\mathit{\Omega}} \left(\kappa\nabla\phi\otimes\nabla\phi + \left(\mu\phi - \psi -\frac{1}{2}\kappa\nabla\phi\cdot\nabla\phi\right)\boldsymbol{I}\right) : \nabla\delta\boldsymbol{v}\,\mathrm{d}V
        """
        kort = kappa*ufl.outer(ufl.grad(phi),ufl.grad(phi)) + (mu*phi - psi - 0.5*kappa*ufl.dot(ufl.grad(phi),ufl.grad(phi)))*self.I
        if return_type=="weak":
            return ufl.inner(kort, ufl.grad(self.var_v)) * ddomain
        elif return_type=="strong":
            return ufl.div(kort)
        else:
            raise ValueError("Unknown return type.")

    # alpha for consistent mass-averaged CH-NS
    def get_alpha_chns(self, rho, phi):
        drho = ufl.diff(rho, phi)
        return -drho / (rho - drho*phi)

    def get_alpha_chns_(self, rho):
        return -(rho[1]-rho[0])/(rho[0]+rho[1])

# ALE fluid mechanics variational forms class
# Principle of Virtual Power
# TeX: \delta \mathcal{P} = \delta \mathcal{P}_{\mathrm{kin}} + \delta \mathcal{P}_{\mathrm{int}} - \delta \mathcal{P}_{\mathrm{ext}} = 0, \quad \forall \; \delta\boldsymbol{v}

# gradients of a vector field transform according to:
# grad(u) = Grad(u) * F^(-1)
# gradients of a scalar field transform according to:
# grad(p) = F^(-T) * Grad(p)
# divergences of a tensor/vector field transform according to:
# div(A) = Grad(A) : F^(-T)

# Piola identity for a vector field:
# J div(a) = Div(J F^{-1} a)
# Piola identity for a second-order tensor field:
# J div(A) = Div(J A F^{-T})

class variationalform_ale(variationalform):
    # Kinetic virtual power \delta \mathcal{P}_{\mathrm{kin}}
    def deltaW_kin_navierstokes_transient(self, amom, v, rho, rhodot, ddomain, w=None, F=None, chi=None):
        J = ufl.det(F)
        rho_ = self.get_density(rho, chi=chi)
        if self.momentum_formulation == "advective":
            assert(chi is None)
            """ TeX:
            \int\limits_{\mathit{\Omega}_0}\widehat{J}\rho\left(\left.\frac{\partial\boldsymbol{v}}{\partial t}\right|_{\boldsymbol{x}_0} + (\nabla_0\boldsymbol{v}\widehat{\boldsymbol{F}}^{-1})(\boldsymbol{v}-\widehat{\boldsymbol{w}})\right)\cdot\delta \boldsymbol{v}\,\mathrm{d}V
            """
            return ufl.dot(J*amom + J*rho_*ufl.grad(v) * ufl.inv(F) * (v - w), self.var_v) * ddomain
        elif self.momentum_formulation == "conservative":
            """ TeX:
            \int\limits_{\mathit{\Omega}_0}\left(\left.\frac{\partial(\widehat{J}\rho\boldsymbol{v})}{\partial t}\right|_{\boldsymbol{x}_0} + \nabla_0\cdot\left(\widehat{J}\rho(\boldsymbol{v}\otimes(\boldsymbol{v}-\widehat{\boldsymbol{w}}))\widehat{\boldsymbol{F}}^{-\mathrm{T}}\right)\right)\cdot\delta \boldsymbol{v}\,\mathrm{d}V
            """
            return ufl.dot(amom + ufl.div(J*rho_*ufl.outer(v, v - w)*ufl.inv(F).T), self.var_v) * ddomain  # NOTE: amom already scaled with J
        elif self.momentum_formulation == "energy_split":
            """ TeX:
            \int\limits_{\mathit{\Omega}} \left(\frac{1}{2}\boldsymbol{v}\frac{\partial(\widehat{J}\rho)}{\partial t} + \widehat{J}\rho\frac{\partial\boldsymbol{v}}{\partial t} + \frac{1}{2}\boldsymbol{v}\nabla_0\cdot(\widehat{J}\widehat{\boldsymbol{F}}^{-1}\rho(\boldsymbol{v}-\widehat{\boldsymbol{w}})) + \widehat{J}\rho(\nabla_0\boldsymbol{v}\widehat{\boldsymbol{F}}^{-1})(\boldsymbol{v}-\widehat{\boldsymbol{w}})\right) \cdot \delta\boldsymbol{v} \,\mathrm{d}V
            """
            fac = -0.5 if self.discr_cons else 0.5
            jfac = 1.0 if self.discr_cons else J
            return ufl.dot(fac*v*rhodot + jfac*amom + 0.5*v*ufl.div(J*ufl.inv(F)*rho_*(v-w)) + J*rho_*ufl.grad(v) * ufl.inv(F) * (v - w), self.var_v) * ddomain  # NOTE: rhodot represents d(J*rho)/dt
        elif self.momentum_formulation == "energy_split_skewsym":
            """ TeX:
            \int\limits_{\mathit{\Omega}} \left(\left(\frac{1}{2}\boldsymbol{v}\frac{\partial(\widehat{J}\rho)}{\partial t} + \widehat{J}\rho\frac{\partial\boldsymbol{v}}{\partial t}\right) \cdot \delta\boldsymbol{v} + \frac{1}{2}\nabla_0\boldsymbol{v}\widehat{\boldsymbol{F}}^{-1} : \widehat{J}\rho(\delta\boldsymbol{v}\otimes(\boldsymbol{v}-\widehat{\boldsymbol{w}})) - \frac{1}{2}\nabla_0\delta\boldsymbol{v}\widehat{\boldsymbol{F}}^{-1} : \widehat{J}\rho(\boldsymbol{v}\otimes(\boldsymbol{v}-\widehat{\boldsymbol{w}}))\right)\mathrm{d}V
            """
            fac = -0.5 if self.discr_cons else 0.5
            jfac = 1.0 if self.discr_cons else J
            return (ufl.dot(fac*v*rhodot + jfac*amom, self.var_v) + 0.5*ufl.inner(ufl.grad(v) * ufl.inv(F), J*rho_*ufl.outer(self.var_v, v - w)) - 0.5*ufl.inner(ufl.grad(self.var_v) * ufl.inv(F), J*rho_*ufl.outer(v, v - w))) * ddomain  # NOTE: rhodot represents d(J*rho)/dt
        else:
            raise ValueError("Unknown fluid momentum formulation! Choose either 'advective', 'conservative', or 'energy_split'.")

    def deltaW_kin_navierstokes_steady(self, v, rho, ddomain, w=None, F=None, chi=None):
        J = ufl.det(F)
        rho_ = self.get_density(rho, chi=chi)
        if self.momentum_formulation == "advective":
            assert(chi is None)
            """ TeX:
            \int\limits_{\mathit{\Omega}_0}\widehat{J}\rho(\nabla_0\boldsymbol{v}\boldsymbol{F}^{-1})\boldsymbol{v}\cdot\delta \boldsymbol{v}\,\mathrm{d}V
            """
            return J*rho_ * ufl.dot(ufl.grad(v) * ufl.inv(F) * v, self.var_v) * ddomain  # NOTE: No domain velocity here! ... Really?!
        elif self.momentum_formulation == "conservative":
            """ TeX:
            \int\limits_{\mathit{\Omega}_0}\nabla_0\cdot\left(\widehat{J}\rho(\boldsymbol{v}\otimes\boldsymbol{v})\widehat{\boldsymbol{F}}^{-\mathrm{T}}\right)\cdot\delta \boldsymbol{v}\,\mathrm{d}V
            """
            return ufl.dot(ufl.div(J*rho_*ufl.outer(v, v)*ufl.inv(F).T), self.var_v) * ddomain  # NOTE: No domain velocity here! ... Really?!
        else:
            raise ValueError("Unknown fluid momentum formulation! Choose either 'advective', 'conservative', or 'energy_split'.")

    def deltaW_kin_stokes_transient(self, amom, v, rho, ddomain, w=None, F=None, chi=None):
        J = ufl.det(F)
        rho_ = self.get_density(rho, chi=chi)
        if self.momentum_formulation == "advective":
            assert(chi is None)
            """ TeX:
            \int\limits_{\mathit{\Omega}_0}\widehat{J}\rho\left(\left.\frac{\partial\boldsymbol{v}}{\partial t}\right|_{\boldsymbol{x}_0} + (\nabla_0\boldsymbol{v}\widehat{\boldsymbol{F}}^{-1})(-\widehat{\boldsymbol{w}})\right)\cdot\delta \boldsymbol{v}\,\mathrm{d}V
            """
            return ufl.dot(J*amom + J*rho_*ufl.grad(v) * ufl.inv(F) * (-w), self.var_v) * ddomain
        elif self.momentum_formulation == "conservative":
            """ TeX:
            \int\limits_{\mathit{\Omega}_0}\left(\left.\frac{\partial(\widehat{J}\rho\boldsymbol{v})}{\partial t}\right|_{\boldsymbol{x}_0} + \nabla_0\cdot\left(\widehat{J}\rho(\boldsymbol{v}\otimes(-\widehat{\boldsymbol{w}}))\widehat{\boldsymbol{F}}^{-\mathrm{T}}\right)\right)\cdot\delta \boldsymbol{v}\,\mathrm{d}V
            """
            return ufl.dot(amom + ufl.div(J*rho_*ufl.outer(v, -w)*ufl.inv(F).T), self.var_v) * ddomain  # NOTE: amom already scaled with correct J!
        else:
            raise ValueError("Unknown fluid momentum formulation! Choose either 'advective', 'conservative', or 'energy_split'.")

    # Internal virtual power \delta \mathcal{P}_{\mathrm{int}}
    def deltaW_int(self, sig, ddomain, F=None):
        J = ufl.det(F)
        """ TeX:
        \int\limits_{\mathit{\Omega}_0}\widehat{J}\boldsymbol{\sigma}\widehat{\boldsymbol{F}}^{-\mathrm{T}} : \nabla_0\delta\boldsymbol{v}\,\mathrm{d}V
        """
        return ufl.inner(J*sig*ufl.inv(F).T, ufl.grad(self.var_v)) * ddomain

    # conservation of mass in ALE form
    def deltaW_int_pres(self, v, var_p, ddomain, rho=None, w=None, F=None, chi=None, rhodot=None):
        J = ufl.det(F)
        rho_ = self.get_density(rho, chi=chi)
        if self.continuity_formulation == "advective":
            """ TeX:
            \int\limits_{\mathit{\Omega}_0}\left(\widehat{J}\left.\frac{\partial\rho}{\partial t}\right|_{\boldsymbol{x}_0} + \widehat{J}\widehat{\boldsymbol{F}}^{-\mathrm{T}}\nabla_0\rho\cdot(\boldsymbol{v}-\widehat{\boldsymbol{w}}) + \rho\nabla_0\cdot\left(\widehat{J}\widehat{\boldsymbol{F}}^{-1}\boldsymbol{v}\right)\right)\delta p\,\mathrm{d}V = 0
            """
            return (J*rhodot + J*ufl.dot(ufl.inv(F).T*ufl.grad(rho_), v-w) + rho_*ufl.div(J*ufl.inv(F)*v)) * var_p * ddomain
        elif self.continuity_formulation == "conservative":
            """ TeX:
            \int\limits_{\mathit{\Omega}_0}\left(\left.\frac{\partial(\widehat{J}\rho)}{\partial t}\right|_{\boldsymbol{x}_0} + \nabla_0\cdot\left(\widehat{J}\widehat{\boldsymbol{F}}^{-1}\rho(\boldsymbol{v}-\widehat{\boldsymbol{w}})\right)\right)\delta p\,\mathrm{d}V = 0
            """
            return (rhodot + ufl.div(J*ufl.inv(F)*rho_*(v-w))) * var_p * ddomain  # NOTE: rhodot represents d(J*rho)/dt
        elif self.continuity_formulation=="reduced":
            """ TeX:
            \int\limits_{\mathit{\Omega}_0}\nabla_0\cdot(\widehat{J}\boldsymbol{F}^{-1}\boldsymbol{v})\,\delta p\,\mathrm{d}V = 0
            """
            # NOTE: If discretely conservative time scheme is chosen, Jdot should be the time-discretely evolved J, not "ufl.div(J*ufl.inv(F)*w)"
            return (rhodot + ufl.div(J*ufl.inv(F)*(v-w))) * var_p * ddomain  # NOTE: rhodot represents dJ/dt
        else:
            raise ValueError("Unknown fluid continuity formulation! Choose either 'advective', 'conservative', or 'reduced'.")

    # CH-NS part for reduced mass formulation
    def deltaW_int_pres_reduced_ch(self, alpha, Jflux, var_p, ddomain, F=None):
        J = ufl.det(F)
        """ TeX:
        \int\limits_{\mathit{\Omega}_0}(\alpha\,\widehat{J}\boldsymbol{F}^{-1}\boldsymbol{J}\cdot\nabla\delta p)\,\mathrm{d}V = 0
        """
        return J*ufl.dot(alpha*ufl.inv(F)*Jflux, ufl.grad(var_p)) * ddomain

    def res_v_strong_navierstokes_transient(self, amom, v, rho, rhodot, sig, fsource, w=None, F=None, chi=None):
        return self.f_inert_strong_navierstokes_transient(amom, v, rho, rhodot, w=w, F=F, chi=chi) - self.f_stress_strong(sig, F=F) - fsource

    def res_v_strong_navierstokes_steady(self, v, rho, sig, fsource, w=None, F=None, chi=None):
        return self.f_inert_strong_navierstokes_steady(v, rho, w=w, F=F, chi=chi) - self.f_stress_strong(sig, F=F) - fsource

    def res_v_strong_stokes_transient(self, a, v, rho, sig, fsource, w=None, F=None, chi=None):
        return self.f_inert_strong_stokes_transient(a, v, rho, w=w, F=F, chi=chi) - self.f_stress_strong(sig, F=F) - fsource

    def res_v_strong_stokes_steady(self, rho, sig, fsource, F=None):
        return -self.f_stress_strong(sig, F=F) - fsource

    def f_inert_strong_navierstokes_transient(self, amom, v, rho, rhodot, w=None, F=None, chi=None):
        J = ufl.det(F)
        rho_ = self.get_density(rho, chi=chi)
        if self.momentum_formulation == "advective":
            assert(chi is None)
            return J*amom + J*rho_*ufl.grad(v) * ufl.inv(F) * (v - w)
        elif self.momentum_formulation == "conservative":
            return amom + ufl.div(J*rho_*ufl.outer(v, v - w)*ufl.inv(F).T)  # NOTE: amom already scaled with correct J!
        elif self.momentum_formulation == "energy_split" or self.momentum_formulation == "energy_split_skewsym":
            fac = -0.5 if self.discr_cons else 0.5
            jfac = 1.0 if self.discr_cons else J
            return fac*v*rhodot + jfac*amom + 0.5*v*ufl.div(J*ufl.inv(F)*rho_*(v-w)) + J*rho_*ufl.grad(v) * ufl.inv(F) * (v - w)
        else:
            raise ValueError("Unknown fluid momentum formulation! Choose either 'advective', 'conservative', or 'energy_split'.")

    def f_inert_strong_navierstokes_steady(self, v, rho, w=None, F=None, chi=None):
        J = ufl.det(F)
        rho_ = self.get_density(rho, chi=chi)
          # NOTE: No domain velocity here! ... Really?!
        if self.momentum_formulation == "advective":
            assert(chi is None)
            return J*rho_ * (ufl.grad(v) * ufl.inv(F) * v)
        elif self.momentum_formulation == "conservative":
            return ufl.div(J*rho_*ufl.outer(v, v)*ufl.inv(F).T)
        elif self.momentum_formulation == "energy_split" or self.momentum_formulation == "energy_split_skewsym":
            return 0.5*v*ufl.div(J*ufl.inv(F)*rho_*v) + J*rho_*ufl.grad(v) * ufl.inv(F) * v
        else:
            raise ValueError("Unknown fluid momentum formulation! Choose either 'advective', 'conservative', or 'energy_split'.")

    def f_inert_strong_stokes_transient(self, amom, v, rho, w=None, F=None, chi=None):
        J = ufl.det(F)
        rho_ = self.get_density(rho, chi=chi)
        if self.momentum_formulation == "advective":
            assert(chi is None)
            return J*amom + J*rho_*ufl.grad(v) * ufl.inv(F) * (-w)
        elif self.momentum_formulation == "conservative":
            return amom + ufl.div(J*rho_*ufl.outer(v, -w)*ufl.inv(F).T)  # NOTE: amom already scaled with correct J!
        elif self.momentum_formulation == "energy_split" or self.momentum_formulation == "energy_split_skewsym":
            fac = -0.5 if self.discr_cons else 0.5
            jfac = 1.0 if self.discr_cons else J
            return fac*v*rhodot + jfac*amom + 0.5*v*ufl.div(J*ufl.inv(F)*rho_*(-w)) + J*rho_*ufl.grad(v) * ufl.inv(F) * (-w)
        else:
            raise ValueError("Unknown fluid momentum formulation! Choose either 'advective', 'conservative', or 'energy_split'.")

    def f_stress_strong(self, sig, F=None):
        J = ufl.det(F)
        return ufl.div(J*sig*ufl.inv(F).T)

    def f_gradp_strong(self, p, F=None):
        J = ufl.det(F)
        return J*ufl.inv(F).T * ufl.grad(p)

    def res_p_strong(self, v, rho, w=None, F=None, chi=None, rhodot=None):
        J = ufl.det(F)
        rho_ = self.get_density(rho, chi=chi)
        if self.continuity_formulation == "advective":
            return J*rhodot + J*ufl.dot(ufl.inv(F).T*ufl.grad(rho_), v-w) + rho_*ufl.div(J*ufl.inv(F)*v)
        elif self.continuity_formulation == "conservative":
            return rhodot + ufl.div(J*ufl.inv(F)*rho_*(v-w)) # NOTE: rhodot is d(J*rho)/dt
        elif self.continuity_formulation=="reduced":
            # NOTE: If discretely conservative time scheme is chosen, Jdot should be the time-discretely evolved J, not "ufl.div(J*ufl.inv(F)*w)"
            return rhodot + ufl.div(J*ufl.inv(F)*(v-w))  # NOTE: rhodot is dJ/dt
        else:
            raise ValueError("Unknown fluid continuity formulation! Choose either 'advective', 'conservative', or 'reduced'.")

    def res_p_strong_reduced_ch(self, alpha, Jflux, F=None):
        J = ufl.det(F)
        return ufl.div(J*ufl.inv(F)*alpha*Jflux)

    # stabilized Neumann BC - Esmaily Moghadam et al. 2011
    def deltaW_ext_stabilized_neumann(self, v, beta, dboundary, w=None, F=None):
        J = ufl.det(F)
        vwn = ufl.dot(v - w, J * ufl.inv(F).T * self.n0)
        return beta * (ufl.min_value(vwn, 0.0) * ufl.dot(v, self.var_v) * dboundary)

    # mod. stabilized Neumann BC
    def deltaW_ext_stabilized_neumann_mod(self, v, beta, gamma, dboundary, w=None, F=None):
        J = ufl.det(F)
        vwn = ufl.dot(v - w, J * ufl.inv(F).T * self.n0)
        return beta * (
            (vwn**2.0) / (vwn**2.0 + 0.01 * gamma**2.0) * ufl.min_value(vwn, 0.0) * ufl.dot(v, self.var_v) * dboundary
        )  # version from Esmaily Moghadam et al. 2011 if gamma = 0

    # Robin condition for valve, over internal surface
    def deltaW_ext_robin_valve(self, v, beta, dboundary, fcts="+", w=None, F=None):
        return (-(beta * ufl.dot((v - w), self.var_v)))(fcts) * dboundary

    def deltaW_ext_robin_valve_deriv_visc(self, v, dboundary, fcts="+", w=None, F=None):
        return (-(ufl.dot((v - w), self.var_v)))(fcts) * dboundary

    # Robin condition for valve, over internal surface - normal direction
    def deltaW_ext_robin_valve_normal_ref(self, v, beta, dboundary, fcts="+", w=None, F=None):
        return (-(beta * ufl.dot(ufl.outer(self.n0, self.n0) * (v - w), self.var_v)))(fcts) * dboundary

    ### SUPG/PSPG stabilization
    def stab_supg(
        self,
        sc,
        v,
        tstfnc_v,
        res_v_strong,
        tau_m,
        ddomain,
        w=None,
        F=None,
        symmetric=False,
    ):
        vel = v - w  # streamline direction should be relavive velocity in ALE
        # NOTE: J=det(F) already included in res_v_strong
        if symmetric:  # modification to make the effective stress symmetric - experimental, use with care...
            return sc * ufl.dot(tau_m * ufl.sym(ufl.grad(tstfnc_v) * ufl.inv(F)) * vel, res_v_strong) * ddomain
        else:
            return sc * ufl.dot(tau_m * ufl.grad(tstfnc_v) * ufl.inv(F) * vel, res_v_strong) * ddomain

    def stab_pspg(self, sc, tstfnc_p, res_v_strong, tau_m, rho, ddomain, F=None, chi=None):
        # NOTE: J=det(F) already included in res_v_strong
        if self.continuity_formulation=="conservative" or self.continuity_formulation=="advective":
            return sc * ufl.dot(tau_m * ufl.inv(F).T * ufl.grad(tstfnc_p), res_v_strong) * ddomain
        elif self.continuity_formulation=="reduced":
            rho_ = sum(rho) / len(rho)
            return sc * (1.0/rho_)*ufl.dot(tau_m * ufl.inv(F).T * ufl.grad(tstfnc_p), res_v_strong) * ddomain
        else:
            raise ValueError("Unknown fluid continuity formulation!")

    def stab_lsic(self, sc, tstfnc_v, res_p_strong, tau_c, rho, ddomain, F=None, chi=None, rp="full"):
        # NOTE: J=det(F) already included in res_p_strong
        if self.continuity_formulation=="conservative" or self.continuity_formulation=="advective":
            return sc * tau_c * ufl.inner(ufl.grad(tstfnc_v), ufl.inv(F).T) * res_p_strong * ddomain
        elif self.continuity_formulation=="reduced":
            if rp=="full_conequiv": rho_ = sum(rho) / len(rho)
            else: rho_ = self.get_density(rho, chi=chi)
            return sc * tau_c * ufl.inner(ufl.grad(tstfnc_v), ufl.inv(F).T) * rho_ * res_p_strong * ddomain
        else:
            raise ValueError("Unknown fluid continuity formulation!")

    def stab_lsic_reduced_ch(self, sc, tstfnc_p, alpha, M, res_c, tau_c, rho, ddomain, F=None, chi=None, rp="full"):
        # NOTE: J=det(F) already included in res_c
        assert(self.continuity_formulation=="reduced")
        if rp=="full_conequiv": rho_ = sum(rho) / len(rho)
        else: rho_ = self.get_density(rho, chi=chi)
        return sc * alpha**2. * tau_c * ufl.inner(ufl.grad(M * ufl.inv(F).T * ufl.grad(tstfnc_p)), ufl.inv(F).T) * rho_ * res_c * ddomain

    # cross-stress from RBVMS stabilization
    def stab_cross(
        self,
        sc,
        v,
        tstfnc_v,
        res_v_strong,
        tau_m,
        ddomain,
        w=None,
        F=None,
        chi=None,
    ):
        vel = v - w  # streamline direction should be relavive velocity in ALE
        if self.momentum_formulation == "energy_split_skewsym":
            return sc * 0.5 * tau_m * (ufl.inner(ufl.grad(tstfnc_v) * ufl.inv(F), ufl.outer(vel, res_v_strong)) - ufl.inner(ufl.grad(vel) * ufl.inv(F), ufl.outer(tstfnc_v, res_v_strong))) * ddomain
        else:
            return sc * ufl.inner(tau_m * ufl.grad(tstfnc_v) * ufl.inv(F), ufl.outer(vel, res_v_strong)) * ddomain

    # Reynolds subgrid stress from RBVMS stabilization
    def stab_reysub(
        self,
        sc,
        rho,
        tstfnc_v,
        res_v_strong,
        tau_m,
        ddomain,
        w=None,
        F=None,
        chi=None,
    ):
        J = ufl.det(F)
        rho_ = self.get_density(rho, chi=chi)
        return -sc * tau_m**2.0 / (J*rho_) * ufl.inner(ufl.grad(tstfnc_v) * ufl.inv(F), ufl.outer(res_v_strong, res_v_strong)) * ddomain

    def stab_cip(self, sc, tau_cip, rho, p, tstfnc_p, dboundary, F=None, chi=None):
        J = ufl.det(F)
        rho_ = self.get_density(rho, chi=chi)
        a = ufl.inv(F).T * self.n0
        a_norm = ufl.sqrt(ufl.inner(a, a))
        n = a / a_norm
        J_gamma = J * a_norm
        if self.continuity_formulation=="conservative" or self.continuity_formulation=="advective":
            rho_bar = sum(rho) / len(rho)
            return sc * ufl.avg(rho_bar*tau_cip/rho_) * ufl.jump(ufl.inv(F).T * ufl.grad(p), n) * ufl.jump(ufl.inv(F).T * ufl.grad(tstfnc_p), n) * J_gamma("+") * dboundary
        elif self.continuity_formulation=="reduced":
            return sc * ufl.avg(tau_cip/rho_) * ufl.jump(ufl.inv(F).T * ufl.grad(p), n) * ufl.jump(ufl.inv(F).T * ufl.grad(tstfnc_p), n) * J_gamma("+") * dboundary
        else:
            raise ValueError("Unknown fluid continuity formulation!")

    def acc_momentum_dt(self, a, v, rho, w=None, F=None, phi=None, chi=None, phidot=None):
        rho_ = self.get_density(rho, chi=chi)
        J = ufl.det(F)
        if self.momentum_formulation == "advective":
            assert(phi is None)
            return rho_*a  # NOTE: J-scaling is done in NS momentum form!
        elif self.momentum_formulation == "conservative":
            rhodot_ = self.drho_dt(rho, w=w, F=F, phi=phi, chi=chi, phidot=phidot, frm="conservative")  # already scaled by J
            return rhodot_*v + J*rho_*a
        elif self.momentum_formulation == "energy_split" or self.momentum_formulation == "energy_split_skewsym":
            return rho_*a  # NOTE: J-scaling is done in NS momentum form!
        else:
            raise ValueError("Unknown fluid momentum formulation! Choose either 'advective', 'conservative', or 'energy_split'.")

    def drho_dt(self, rho, w=None, F=None, phi=None, chi=None, phidot=None, frm="advective"):
        rho_ = self.get_density(rho, chi=chi)
        J = ufl.det(F)
        if phi is not None:
            rhodot_ = ufl.diff(rho_,phi) * phidot
        else:
            rhodot_ = ufl.as_ufl(0)
        if frm == "advective":
            return rhodot_  # NOTE: J-scaling is done in NS mass form!
        elif frm == "conservative":
            Jdot = self.dJ_dt(w=w, F=F)
            return J*rhodot_ + rho_*Jdot
        else:
            raise ValueError("Unknown formulation!")

    def dJ_dt(self, w=None, F=None):
        J = ufl.det(F)
        return ufl.div(J*ufl.inv(F)*w)

    ### Flux coupling conditions

    # flux
    # TeX: \int\limits_{\mathit{\Gamma}} (\boldsymbol{v}-\widehat{\boldsymbol{w}})\cdot\boldsymbol{n}\,\mathrm{d}a =
    #      \int\limits_{\mathit{\Gamma}_0} (\boldsymbol{v}-\widehat{\boldsymbol{w}})\cdot J\boldsymbol{F}^{-\mathrm{T}}\boldsymbol{n}_0\,\mathrm{d}A
    def flux(self, v, dboundary, w=None, F=None, fcts=None, n0sub=None):
        if n0sub is None:
            n0 = self.n0
        else:
            n0 = n0sub  # for flux on submesh, we need the submesh normal
        J = ufl.det(F)
        if fcts is None:
            return J * ufl.dot(ufl.inv(F).T * n0, (v - w)) * dboundary
        else:
            return (J * ufl.dot(ufl.inv(F).T * n0, (v - w)))(fcts) * dboundary

    # capillary force in multiphase flow
    def capillary_force(self, phi, mu, ddomain, F=None, return_type="weak"):
        """ TeX:
        \int\limits_{\mathit{\Omega}_0} \widehat{J}\phi\widehat{\boldsymbol{F}}^{-\mathrm{T}}\nabla_{0}\mu \cdot \delta\boldsymbol{v} \,\mathrm{d}V
        """
        J = ufl.det(F)
        cap = J * phi * ufl.inv(F).T*ufl.grad(mu)
        if return_type=="weak":
            return ufl.dot(cap, self.var_v) * ddomain
        elif return_type=="strong":
            return cap
        else:
            raise ValueError("Unknown return type.")

    # Generalized form of Korteweg stress in multiphase flow
    def korteweg_stress(self, phi, mu, psi, kappa, ddomain, F=None, return_type="weak"):
        """ TeX:
        \int\limits_{\mathit{\Omega}_0} \widehat{J}\left(\kappa\widehat{\boldsymbol{F}}^{-\mathrm{T}}\nabla_0\phi\otimes\widehat{\boldsymbol{F}}^{-\mathrm{T}}\nabla_0\phi + \left(\mu\phi - \psi -\frac{1}{2}\kappa\widehat{\boldsymbol{F}}^{-\mathrm{T}}\nabla_0\phi\cdot\widehat{\boldsymbol{F}}^{-\mathrm{T}}\nabla_0\phi\right)\boldsymbol{I}\right)\widehat{\boldsymbol{F}}^{-\mathrm{T}} : \nabla_0\delta\boldsymbol{v}\,\mathrm{d}V
        """
        J = ufl.det(F)
        kort = J * (kappa*ufl.outer(ufl.inv(F).T*ufl.grad(phi), ufl.inv(F).T*ufl.grad(phi)) + (mu*phi - psi - 0.5*kappa*ufl.dot(ufl.inv(F).T*ufl.grad(phi), ufl.inv(F).T*ufl.grad(phi)))*self.I) * ufl.inv(F).T
        if return_type=="weak":
            return ufl.inner(kort, ufl.grad(self.var_v)) * ddomain
        elif return_type=="strong":
            return ufl.div(kort)
        else:
            raise ValueError("Unknown return type.")
