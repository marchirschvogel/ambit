#!/usr/bin/env python3

# Copyright (c) 2019-2026, Dr.-Ing. Marc Hirschvogel
# All rights reserved.

# This source code is licensed under the MIT-style license found in the
# LICENSE file in the root directory of this source tree.

import ufl
from ..variationalform import variationalform_base

class variationalform(variationalform_base):
    def __init__(
        self,
        tstfncs=None,
        trlfncs=None,
        n0=None,
        x_ref=None,
        ro0=None,
    ):
        self.var_phi = tstfncs[0]
        self.var_mu = tstfncs[1]
        variationalform_base.__init__(self, tstfncs=tstfncs, n0=n0, x_ref=x_ref, ro0=ro0)

    def cahnhilliard_phase(self, jphidot, phi, Jflux, ddomain, v=None, w=None, F=None):
        # advection term if coupled to fluid flow
        if v is not None:
            # NOTE: We should use the conservative form, NOT "ufl.dot(v, ufl.grad(phi))"
            advec = ufl.div(phi*v)
        else:
            advec = ufl.as_ufl(0)
        """ TeX:
        \int\limits_{\mathit{\Omega}} \left(\frac{\partial \phi}{\partial t} + \nabla\cdot(\phi\boldsymbol{v})\right) \delta \phi \, \mathrm{d}V - \int\limits_{\mathit{\Omega}} \boldsymbol{J} \cdot \nabla \delta \phi \, \mathrm{d}V = 0
        """
        return ( ufl.inner(jphidot, self.var_phi) + ufl.inner(advec, self.var_phi) - ufl.inner(Jflux, ufl.grad(self.var_phi)) ) * ddomain

    def cahnhilliard_potential(self, phi, mu, driv_force, kappa, ddomain, F=None):
        """ TeX:
        \int\limits_{\mathit{\Omega}} \mu \,\delta\mu \, \mathrm{d}V - \int\limits_{\mathit{\Omega}} \frac{\mathrm{d}\psi}{\mathrm{d}\phi} \delta\mu \,\mathrm{d}V - \int\limits_{\mathit{\Omega}} \kappa \nabla \phi \cdot \nabla \delta\mu \, \mathrm{d}V = 0
        """
        return ( ufl.inner(mu, self.var_mu) - ufl.inner(driv_force, self.var_mu) - kappa*ufl.inner(ufl.grad(phi), ufl.grad(self.var_mu)) ) * ddomain

    def weakform_neumann_wetting(self, c1, dboundary, F=None):
        return c1 * self.var_mu * dboundary

    def weakform_robin_wetting(self, phi, phidot, c1, dboundary, v=None, F=None):
        return (c1 * (1. - phi**2.) * self.var_mu) * dboundary

    def weakform_neumann_flux(self, c1, dboundary, F=None):
        return c1 * self.var_phi * dboundary

    def weakform_robin_flux(self, phi, c1, phi0, dboundary, F=None):
        return (c1 * (phi - phi0) * self.var_phi) * dboundary

    def weakform_advective_influx(self, phi, c1, phi0, dboundary, v=None, w=None, F=None):
        vn = ufl.dot(v, self.n0)
        return (c1 * ufl.max_value(-vn, 0.0) * (phi - phi0) * self.var_phi) * dboundary

    def source_term_phi(self, func, phi_prod, ddomain, F=None, phi=None, return_type="weak"):
        source = func * 0.5*(phi_prod - phi)
        if return_type=="weak":
            return ufl.dot(source, self.var_phi) * ddomain
        elif return_type=="strong":
            return source
        else:
            raise ValueError("Unknown return type.")

    def cahnhilliard_phidot(self, phidot, phi, w=None, F=None):
        return phidot

    def res_phi_strong(self, jphidot, phi, Jflux, v=None, w=None, F=None):
        # advection term if coupled to fluid flow
        if v is not None:
            # NOTE: We should use the conservative form, NOT "ufl.dot(v, ufl.grad(phi))"
            advec = ufl.div(phi*v)
        else:
            advec = ufl.as_ufl(0)
        return jphidot + advec + ufl.div(Jflux)

    def res_phi_strong_advec(self, phi, v=None, w=None, F=None):
        return ufl.div(phi*v)

    def res_phi_strong_dt_advec(self, jphidot, phi, v=None, w=None, F=None):
        J = ufl.det(F)
        return jphidot + ufl.div(phi*v)

    # SUPG advection stabilization
    def stab_supg(
        self,
        sc,
        tstfnc_phi,
        v,
        res_phi_strong,
        tau_m,
        ddomain,
        w=None,
        F=None,
    ):
        return sc * ufl.dot(tau_m * ufl.dot(ufl.grad(tstfnc_phi), v), res_phi_strong) * ddomain

    def stab_rbvms_vprime(self, sc, tstfnc_phi, phi, rho, res_v_strong, tau_m, ddomain, w=None, F=None, chi=None):
        rho_ = self.get_density(rho, chi=chi)
        return sc * tau_m * (phi/rho_) * ufl.dot(ufl.grad(tstfnc_phi), res_v_strong) * ddomain

    def stab_rbvms_pprime(self, sc, tstfnc_phi, alpha, M, res_c, tau_c, rho, ddomain, cont_form, F=None, chi=None, rp="full"):
        if cont_form=="conservative" or cont_form=="advective":
            return sc * alpha * tau_c * ufl.div(M * ufl.grad(tstfnc_p)) * res_c * ddomain
        elif cont_form=="reduced":
            if rp=="full_conequiv": rho_ = sum(rho) / len(rho)
            else: rho_ = self.get_density(rho, chi=chi)
            return sc * alpha * tau_c * ufl.div(M * ufl.grad(tstfnc_p)) * rho_ * res_c * ddomain
        else:
            raise ValueError("Unknown fluid continuity formulation!")

    def stab_cip(self, tau_cip, Jflux, Mob, dboundary, var_, F=None):
        return tau_cip * ufl.jump(Jflux, self.n0) * ufl.jump(-Mob * ufl.grad(var_), self.n0) * dboundary

# gradients of a scalar field transform according to:
# grad(phi) = F^(-T) * Grad(phi)

class variationalform_ale(variationalform):
    def cahnhilliard_phase(self, jphidot, phi, Jflux, ddomain, v=None, w=None, F=None):
        J = ufl.det(F)
        # advection term if coupled to fluid flow
        if v is not None:
            # NOTE: We should use the conservative form, NOT "ufl.dot(v-w, ufl.inv(F).T*ufl.grad(phi))"
            advec = ufl.div(J*ufl.inv(F)*phi*(v-w))
        else:
            advec = ufl.as_ufl(0)
        """ TeX:
        \int\limits_{\mathit{\Omega}_0} \left(\left.\frac{\partial (\widehat{J}\phi)}{\partial t}\right|_{\boldsymbol{x}_0} + \nabla_0\cdot(\widehat{J}\widehat{\boldsymbol{F}}^{-1}\phi\,(\boldsymbol{v}-\widehat{\boldsymbol{w}}))\right) \delta \phi \, \mathrm{d}V - \int\limits_{\mathit{\Omega}_0} \widehat{J}\widehat{\boldsymbol{F}}^{-1}\boldsymbol{J} \cdot \nabla_0 \delta \phi \, \mathrm{d}V = 0
        """
        return ( ufl.inner(jphidot, self.var_phi) + ufl.inner(advec, self.var_phi) - J*ufl.inner(ufl.inv(F)*Jflux, ufl.grad(self.var_phi)) ) * ddomain

    def cahnhilliard_potential(self, phi, mu, driv_force, kappa, ddomain, F=None):
        J = ufl.det(F)
        """ TeX:
        \int\limits_{\mathit{\Omega}_0} \widehat{J}\mu \,\delta\mu \, \mathrm{d}V - \int\limits_{\mathit{\Omega}_0} \widehat{J}\frac{\mathrm{d}\psi}{\mathrm{d}\phi} \delta\mu \,\mathrm{d}V - \int\limits_{\mathit{\Omega}_0} \kappa\,\widehat{J} \widehat{\boldsymbol{F}}^{-1}\widehat{\boldsymbol{F}}^{-\mathrm{T}}\nabla_0 \phi \cdot \nabla_0 \delta\mu \, \mathrm{d}V = 0
        """
        return ( J*ufl.inner(mu, self.var_mu) - J*ufl.inner(driv_force, self.var_mu) - J*kappa*ufl.inner(ufl.inv(F)*ufl.inv(F).T*ufl.grad(phi), ufl.grad(self.var_mu)) ) * ddomain

    def weakform_neumann_wetting(self, c1, dboundary, F=None):
        J = ufl.det(F)
        ja = J * ufl.sqrt(ufl.dot(self.n0, (ufl.inv(F) * ufl.inv(F).T) * self.n0))
        return c1 * self.var_mu * ja*dboundary

    def weakform_robin_wetting(self, phi, phidot, c1, dboundary, v=None, F=None):
        J = ufl.det(F)
        ja = J * ufl.sqrt(ufl.dot(self.n0, (ufl.inv(F) * ufl.inv(F).T) * self.n0))
        return (c1 * (1. - phi**2.) * self.var_mu) * ja*dboundary

    def weakform_neumann_flux(self, c1, dboundary, F=None):
        J = ufl.det(F)
        ja = J * ufl.sqrt(ufl.dot(self.n0, (ufl.inv(F) * ufl.inv(F).T) * self.n0))
        return c1 * self.var_phi * ja*dboundary

    def weakform_robin_flux(self, phi, c1, phi0, dboundary, F=None):
        J = ufl.det(F)
        ja = J * ufl.sqrt(ufl.dot(self.n0, (ufl.inv(F) * ufl.inv(F).T) * self.n0))
        return (c1 * (phi - phi0) * self.var_phi) * ja*dboundary

    def weakform_advective_influx(self, phi, c1, phi0, dboundary, v=None, w=None, F=None):
        J = ufl.det(F)
        vwn = ufl.dot(v - w, J * ufl.inv(F).T * self.n0)
        return (c1 * ufl.max_value(-vwn, 0.0) * (phi - phi0) * self.var_phi) * dboundary

    def source_term_phi(self, func, phi_prod, ddomain, F=None, phi=None, return_type="weak"):
        J = ufl.det(F)
        source = J * func * 0.5*(phi_prod - phi)
        if return_type=="weak":
            return ufl.dot(source, self.var_phi) * ddomain
        elif return_type=="strong":
            return source
        else:
            raise ValueError("Unknown return type.")

    def cahnhilliard_phidot(self, phidot, phi, w=None, F=None):
        J = ufl.det(F)
        Jdot = ufl.div(J*ufl.inv(F)*w)
        return J*phidot + phi*Jdot

    def res_phi_strong(self, jphidot, phi, Jflux, v=None, w=None, F=None):
        J = ufl.det(F)
        # advection term if coupled to fluid flow
        if v is not None:
            # NOTE: We should use the conservative form, NOT "ufl.dot(v-w, ufl.inv(F).T*ufl.grad(phi))"
            advec = ufl.div(J*ufl.inv(F)*phi*(v-w))
        else:
            advec = ufl.as_ufl(0)
        return jphidot + advec + ufl.div(J*ufl.inv(F)*Jflux)

    def res_phi_strong_advec(self, phi, v=None, w=None, F=None):
        J = ufl.det(F)
        return ufl.div(J*ufl.inv(F)*phi*(v-w))

    def res_phi_strong_dt_advec(self, jphidot, phi, v=None, w=None, F=None):
        J = ufl.det(F)
        return jphidot + ufl.div(J*ufl.inv(F)*phi*(v-w))

    # SUPG advection stabilization
    def stab_supg(
        self,
        sc,
        tstfnc_phi,
        v,
        res_phi_strong,
        tau_m,
        ddomain,
        w=None,
        F=None,
    ):
        # NOTE: J=det(F) already included in res_phi_strong
        return sc * ufl.dot(tau_m * ufl.dot(ufl.inv(F).T*ufl.grad(tstfnc_phi), v-w), res_phi_strong) * ddomain

    def stab_rbvms_vprime(self, sc, tstfnc_phi, phi, rho, res_v_strong, tau_m, ddomain, w=None, F=None, chi=None):
        # NOTE: J=det(F) already included in res_v_strong
        rho_ = self.get_density(rho, chi=chi)
        return sc * tau_m * (phi/rho_) * ufl.dot(ufl.inv(F).T*ufl.grad(tstfnc_phi), res_v_strong) * ddomain

    def stab_rbvms_pprime(self, sc, tstfnc_phi, alpha, M, res_c, tau_c, rho, ddomain, cont_form, F=None, chi=None, rp="full"):
        # NOTE: J=det(F) already included in res_c
        if cont_form=="conservative" or cont_form=="advective":
            return sc * alpha * tau_c * ufl.inner(ufl.grad(M * ufl.inv(F).T * ufl.grad(tstfnc_phi)), ufl.inv(F).T) * res_c * ddomain
        elif cont_form=="reduced":
            if rp=="full_conequiv": rho_ = sum(rho) / len(rho)
            else: rho_ = self.get_density(rho, chi=chi)
            return sc * alpha * tau_c * ufl.inner(ufl.grad(M * ufl.inv(F).T * ufl.grad(tstfnc_phi)), ufl.inv(F).T) * rho_ * res_c * ddomain
        else:
            raise ValueError("Unknown fluid continuity formulation!")

    def stab_cip(self, tau_cip, Jflux, Mob, dboundary, var_, F=None):
        J = ufl.det(F)
        return tau_cip * ufl.jump(J*ufl.inv(F)*Jflux, self.n0) * ufl.jump(-J*ufl.inv(F)*Mob * ufl.inv(F).T*ufl.grad(var_), self.n0) * dboundary
