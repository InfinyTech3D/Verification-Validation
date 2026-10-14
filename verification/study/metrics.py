"""The quantities a level measures: one class per metric, so a metric is defined in one place."""

from abc import ABC, abstractmethod

import numpy as np


class Measurement:
    """One solved mesh refinement level, sampled at its quadrature points."""

    def __init__(self, displacement, element_rotations, energy_h, cauchy_stress_h,
                 manufactured_problem, quadrature):
        # ManufacturedProblem Class
        self.manufactured_problem = manufactured_problem

        # MeshQuadrature Class
        self.quadrature = quadrature

        # The FEM displacement and its gradient, interpolated from the field SOFA solved for to the
        # quadrature points.
        self.u_h = quadrature.values(displacement)
        # Pulled back by the element rotations the force field computed.
        gradients = quadrature.grads(displacement)
        if element_rotations is None:
            self.grad_h = gradients
        else:
            identity = np.eye(gradients.shape[-1])
            self.grad_h = np.einsum('eji,eqjk->eqik', element_rotations, identity + gradients) - identity
        # The strain energy SOFA reports for that same solution, from its own element stiffness.
        self.energy_h = energy_h
        # The Cauchy stress SOFA reports at the quadrature points, as a full tensor.
        self.cauchy_stress_h = cauchy_stress_h

        # The manufactured solution's analytical displacement and gradient, evaluated at those same
        # points.
        self.u_exact = quadrature.sample(manufactured_problem.u)
        grad_exact = quadrature.sample(manufactured_problem.grad_u)
        local_grad_exact = manufactured_problem.local_gradient(grad_exact, quadrature.points)
        self.grad_exact = grad_exact if element_rotations is None else local_grad_exact
        self.cauchy_stress_exact = quadrature.sample(manufactured_problem.cauchy_stress)

        # u_error/grad_error are what a metric measures.
        # u_exact/grad_exact (not the error) set its noise floor, computed through the same norm
        self.u_error = self.u_h - self.u_exact
        self.grad_error = self.grad_h - self.grad_exact
        self.cauchy_stress_error = self.cauchy_stress_h - self.cauchy_stress_exact

        self.energy_exact = quadrature.energy(local_grad_exact, manufactured_problem.energy_density)


class Metric(ABC):
    """A quantity measured at every refinement level: how to measure it, and what it is small relative to."""

    name = ""

    @abstractmethod
    def measure(self, measurement):
        """The metric's value on one level."""

    @abstractmethod
    def scale(self, measurement):
        """Reference magnitude the noise floor (relativeNoiseFloor * this) is taken against:
        the norms scale with the field, the energy metrics with the energy."""


class L2(Metric):
    """Root of the integrated squared error:

        ‖e‖_L2 = √(∫ |e|² dΩ),   e = u_h - u
    """

    name = "L2"

    def measure(self, measurement):
        return measurement.quadrature.L2Norm(measurement.u_error)

    def scale(self, measurement):
        return measurement.quadrature.L2Norm(measurement.u_exact)


class H1(Metric):
    """H1 semi-norm of the error, the Frobenius norm of its gradient:

        ‖e‖_H1 = √(∫ ‖∇e‖_F² dΩ),   e = u_h - u
    """

    name = "H1"

    def measure(self, measurement):
        return measurement.quadrature.FrobeniusNorm(measurement.grad_error)

    def scale(self, measurement):
        return measurement.quadrature.FrobeniusNorm(measurement.grad_exact)


class CauchyStress(Metric):
    """L2 norm of the Cauchy stress error, Frobenius over each tensor:

        ‖e‖ = √(∫ ‖e‖_F² dΩ),   e = σ_h - σ
    """

    name = "CauchyStress"

    def measure(self, measurement):
        return measurement.quadrature.FrobeniusNorm(measurement.cauchy_stress_error)

    def scale(self, measurement):
        return measurement.quadrature.FrobeniusNorm(measurement.cauchy_stress_exact)


class ErrorEnergy(Metric):
    """The strain energy the error field carries:

        √(2 ∫ ψ(∇e) dΩ),   e = u_h - u

    SOFA supplies the displacement; ψ and the integration are python's. Left out of METRICS: it is
    H1 under a material weighting, so it restates that column instead of testing anything further.
    """

    name = "ErrorEnergy"

    def measure(self, measurement):
        return float(np.sqrt(2.0 * measurement.quadrature.energy(
            measurement.grad_error, measurement.manufactured_problem.energy_density)))

    def scale(self, measurement):
        return np.sqrt(2.0 * measurement.energy_exact)


class EnergyDifference(Metric):
    """How far the strain energy SOFA reports sits from the one the exact solution carries:

        √(2 |E(u) - E(u_h)|),   E(u) integrated from ψ here, E(u_h) SOFA's getPotentialEnergy
    """

    name = "EnergyDifference"

    def measure(self, measurement):
        return float(np.sqrt(2.0 * abs(measurement.energy_exact - measurement.energy_h)))

    def scale(self, measurement):
        return np.sqrt(2.0 * measurement.energy_exact)


# METRICS is the fixed list of metric instances every level is measured against. Order matters
# because nothing else fixes it: a study iterates over this list to set the column order of every
# printed table and the key order of every JSON record, so reordering it here reorders both.
#
# Expected orders are the case's `expectedOrder`, not a constant here: they follow from the element,
# not the metric, so a P2 case states different numbers for the same metrics (P1: L2 -> 2,
# H1 -> 1, CauchyStress -> 1, ErrorEnergy -> 1, EnergyDifference -> 1).
METRICS = [L2(), H1(), CauchyStress(), EnergyDifference()]
