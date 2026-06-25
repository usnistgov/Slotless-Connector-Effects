# -*- coding: utf-8 -*-
"""
Created on Fri Aug 30 09:47:33 2024

@author: cjl2
"""

# Here we build models of "half connectors" so that we can account for the shape of the connectors on our S-parameter calibration standards.
# The goal is to design the half connectors such that two cascaded half connectors have the same S-parameters as a full-wave simulation of cascaded connectors with the same geometry.


# Change log (these refer to the version in the file name - e.g., ModelConnectors_v7.py is v7. Function name version numbers have a different meaning. Sorry :/)
#
# v1 - First pass, 2.4 mm slotless connector inductance model
# v2 - Add Type N and 3.5 mm
# v3 - Add capacitance estimate
# v4 - Add reference plane for half-connector model (never completed)
# v5 - Switch from MATLAB to Python and incorporate distributed effects
# v6 - Incorporate series capacitance of the pin gap
# v6.1 - Add support for MUFmeas uncertianty propagation
# v7 - Improve capacitance model and add lumped-inductance models

# Function version overview
#
# v0 is an inductance-only model with reference plane translation to account for physical length. 
# v1 tries to account for more distributed effects than v0, but requires a "fudge factor" for the pin gap capacitance.
# v2 adds distributed effects along the radial direction of the pin gap to get rid of the fudge factor. It also adopts inductance-only models for some small features.

# Recomended functions for modeling half connectors
# connector_half_male_v1
# connector_half_female_slotless_v2

# Dependencies
# 
# Anaconda python (https://www.anaconda.com/download)
# scikit-rf (https://scikit-rf.readthedocs.io/en/latest/tutorials/Installation.html)
# RockyMountainEllipseRefactor (stable branch at https://gitlab.nist.gov/gitlab/dcg2/rme-refactor)
# Documentation for RME https://rme-refactor-dcg2-6e8352d25582ae2c4c5845d60e2e6a419dabbbc9f7725.ipages.nist.gov/

# Physical approximations
#
# The metal is lossless
# The dielectric is taken to be vacuum
# Some models ignore pin-gap series capacitance

# Varible descriptions
#
# "orientation" indicates the orientation of the ports of the model. If you think about a female-male junction, the female side has "port 1" orientation, and the male side has "port 2" orientation.
#     For half-connector models, 1 means that the plane at port 1 slices ideal coax and the plane at port 2 slices the pin gap
#     For half-connector models, 2 flips the orientation
# "zero_length" is a boolean that sets whether to deembed the physical length of the model
#     For half-connector models, True means that everything is translated to the outer conductor reference plane with the propagation constant of ideal coax.
#     For full-connector models, True means that everything is translated to the middle of the pin gap.
#     For half-connector models, False means that one plane is at the beginning of the outer chamfer of the inner conductor and the other plane is at the outer conductor reference plane.
#     For full-connector models, False means that the planes are at the beginnings of the outer chamfers of the inner conductors.
# "pr" is the pin recession in units of meters.
#     For half-connector models, positive numbers indicate recessed pins and negative numbers indicate protruding pins.
#     For full-connector models, positive numbers indicate pin gaps and negative numbers indicate overlapping pins. Negative numbers are not physical.

# Todo list
# 
# Test contact resistance
# Test lossy metal
# implement permittivity of air
# Come up with a model that accounts for the actual pin gap and corrects for systematic effects that result from non-ideal pin gaps.
# Come up with a male half connector model that accounts for the influence of the male pin diameter on the female device that is attached to it.
# Vectorize the functions to make them faster for RockyMountainEllipseRefactor (https://gitlab.nist.gov/gitlab/dcg2/rme-refactor)
# Rename things so that v0, v1, and v2 don't have two different meanings.


import numpy as np
import scipy.integrate as integrate
import skrf as rf # scikit-rf
from skrf.media import Coaxial, DistributedCircuit

import connector_effects_models.dataformats as dfm
import xarray as xr


def loop_for_uncertainty_propagation(wrapped):
    # This is a bit of glue code that makes the connector model functions compatible with the RockyMountainEllipseRefactor uncertainty propagator.
    
    # To propagate uncertainty with the RockyMountainEllipseRefactor uncertainty propagator, the function that we propagate uncertainty through needs to accept MUFmeas objects among its inputs and return xarray objects as its output.
    # The functions to model connectors accept numbers as inputs and return scikit-rf network objects as their outputs, so they are not inherently compatible with the uncertainty propagator.
    # Here we get numbers from incoming MUFmeas objects, feed them to the connector modeling function one at a time, and collect the outputs of the connector modeling function in an xarray.
    
    # Ideally, instead of looping over the entries in the incoming MUFmeas objects, we would vectorize our functions. 
    # I can't figure out a good way to vectorize our functions, so I'm just going to loop over them.
    # The loops could run in parallel, but I don't know how to do that either.
    
    # This loops the wrapped function over the first dimension of input parameter arrays.
    # This also converts the outputs of the functions to xarray objects and packages the loop outputs like the uncertainty propagator expects.
    # Specifically, the outputs of each loop are concatenated into an xarray object with the first dimension corresponding to first dimension of the input parameter arrays.
    
    def _wrapper(*args, **kwargs):
        
        # Get the names of the uncertainty mechanisms that we will loop over
        param_locs = None # In xarray lingo, the names of the uncertainty mechanisms are coordinate locations in a dimension of possible uncertainty mechanisms
        for arg in args: # first we search the arguments
            if hasattr(arg, 'parameter_locations'): # If this parameter has uncertainty
                param_locs = arg.parameter_locations # get the names of the uncertainty mechanisms
                break # We should have the same uncertainty mechanisms for each parameter that is a MUFmeas object, so we only need to find one of them
        if param_locs is None: # if there were no uncertainties in the arguments, we move on to the keywork arguments
            for k,v in kwargs.items(): # next we search the key word arguments
                if hasattr(v, 'parameter_locations'):
                    param_locs = v.parameter_locations
                    break # We should have the same uncertainty mechanisms for each parameter that is a MUFmeas object, so we only need to find one of them
        
        # if there were no uncertainty mechanisnm, then just run the function we wrapped
        if param_locs is None: # if there were also no uncertainties in the keywork arguments, then 
            results = wrapped(*args,**kwargs)
            
        # If therre were uncertainty mechanisms, then iterate through the nominal and perturbed parameters
        else:
            results = None # Make an empty output variable
            for ii in range(0,len(param_locs)):
                
                # Assemble the parameters for this iteration
                args_loop = args[:] # make a copy of the list
                for jj,arg in enumerate(args_loop):
                    if hasattr(arg, 'parameter_locations'): # If this is a parameter we are sweeping, it should be an array with a length
                        args_loop[jj] = float(arg[ii]) # Hopefully all the influence quantities are floats...
                kwargs_loop = kwargs.copy() # make a copy of the dictionary
                for k,v in kwargs_loop.items():
                    if hasattr(v, 'parameter_locations'): # If this is a parameter we are sweeping, it should be an array with a length
                        kwargs_loop[k] = float(v[ii]) # Hopefully all the influence quantities are floats...
                
                # Run the function
                network_1 = wrapped(*args_loop,**kwargs_loop)
                
                # Convert the result from a scikit-rf network object to an xarray object
                if network_1.number_of_ports == 1:
                    network_2 = xr.DataArray(
                        network_1.s[:,:,0],
                        dims=("frequency", "s"),
                        coords={"frequency": network_1.f*1E-9, # The Mufmeas object expects units to be GHz
                                's': ["S11"]}
                        )
                if network_1.number_of_ports == 2:
                    network_2 = xr.DataArray(
                        network_1.s,
                        dims=("frequency", "srow", "scol"),
                        coords={"frequency": network_1.f*1E-9, # The Mufmeas object expects units to be GHz
                                'srow': [1, 2],
                                'scol': [1, 2]}
                        )
    
                # Convert from xarray object to RockyMountainEllipse DataFormat object
                if network_1.number_of_ports == 1:
                    network_3 = dfm.as_format(network_2,dfm.s1p_c)
                if network_1.number_of_ports == 2:
                    network_3 = dfm.as_format(network_2,dfm.s2p_c)
                
                # Convert from complex to real-imaginary pairs because we only have file export set up for real-imag pairs at the moment.
                if network_1.number_of_ports == 1:
                    network_4 = dfm.convert(dfm.s1p_ri,network_3)
                if network_1.number_of_ports == 2:
                    network_4 = dfm.convert(dfm.s2p_ri,network_3)
                
                # Add the result to our output
                if results is None: # if this is our first result
                    results = network_4 
                else:
                    results = xr.concat([results,network_4],dim = 'parameter_locations')
                
            results = results.assign_coords({'parameter_locations':param_locs})
        
        return results
    
    return _wrapper


def radial_slot(
        freq: rf.frequency.Frequency = rf.Frequency(1, 50, 50, 'GHz'), # frequency list
        di: float = 1.0423E-3, # meters, inner conductor diameter
        pd: float = 511E-6, # meters, pin diameter
        pg: float = 20E-6, # meters, pin gap is the distance between center conductor pin faces
        ):
    
    # Model the pin gap as a radial slot waveguide that goes from the outer face of an ideal pin gap to the face of the male pin.
    # The two-port network conveys a wave propagating radially inward from a port around the circumference of the pin gap to a port at the surface of the male pin.
    # Port 1 of the model is at the outer face of the pin gap and port 2 of the model is at the face of the male pin.
    
    # Fundamental constants
    mu0 = 4*np.pi*1E-7 # free space permeability, N/A^2
    c = 299792458 # speed of light in vacuum, m/s
    Eps0 = 1/(mu0*c**2) # free space permittivity, F/m
    
    # Material constants, see reference below
    # Specifying Calibration Standards and Kits for Keysight Vector Network Analyzers
    # http://literature.cdn.keysight.com/litweb/pdf/5989-4840EN.pdf (accessed 08-MAY-2024)
    # EpsR = 1.000649 # relative permittivity of air (sea level and 50 % humidity), unitless
    EpsR = 1 # The simulations assumed vacuum
    
    # Start by figuring out how many discreet sections we will use
    n_sections=max(int(np.ceil((di/2-pd/2)/1E-6)),1) # One segment per micron, rounding up, with a minimum of one segment
    
    # Make a list of transmission line segments for the radial slices of the pin gap
    segment_list = []
    for section_num in range(0,n_sections):
        
        # Geometry parameters
        segment_length = (di/2-pd/2)/n_sections # Length of a finite section of radial waveguide, m
        rad = di/2-segment_length/2-section_num*segment_length # Radius for the finite section, m
        
        # Circuit parameters
        C = EpsR*Eps0*2*np.pi*rad/pg # Capacitance per unit length of a parallel plate capacitor in the shape of an annulus with differential radial length, neglecting fringing fields, F/m        
        L = mu0*pg/(2*np.pi*rad) # # Inductance per unit length of a current flowing radially along a parallel plate in the shape of an annulus with differential radial length, neglecting fringing fields, H/m
        
        # Transmission line medium with the circuit parameters above
        tx_line_medium = DistributedCircuit(frequency=freq, z0_port=50, C=C, L=L, R=0, G=0) # Assume no loss
        
        # Finite segment of transmission line
        segment = tx_line_medium.line(segment_length, unit='m')
        
        # Add the segemnt to our list of segments
        segment_list.append(segment)
    
    # Cascade the individual sections of the transmission line
    model_slot = rf.network.cascade_list(segment_list)

    # That's all folks
    return model_slot # 2-port scikit-rf network object

def radial_slot_analytic(
        freq: rf.frequency.Frequency = rf.Frequency(1, 50, 50, 'GHz'),
        di: float = 1.0423E-3,   # meters, inner conductor outer diameter (port 1 at r = di/2)
        pd: float = 511E-6,      # meters, pin diameter (port 2 at r = pd/2)
        pg: float = 20E-6,       # meters, pin gap (= d in the LaTeX)
        z0_port: float = 50.0,   # ohm, reference impedance for S-parameters
        ):
    """
    Analytical 2-port model of the radial-slot (pin-gap) waveguide.

    Solves the Bessel / telegrapher equations derived in the LaTeX document.
    Port 1 is at r = b = di/2  (outer face of the pin gap).
    Port 2 is at r = a = pd/2  (face of the male pin).

    Voltage and current solutions (eq. gen_solution_V / gen_solution_I):
        V(r) = A*H0_1(β r) + B*H0_2(β r)
        I(r) = (i/Z0(r)) * [A*H0_1'(β r) + B*H0_2'(β r)]

    where  Z0(r) = sqrt(μ/ε) * d/(2π r)
    and    β     = ω/c

    S-parameters are formed by imposing the two standard port excitations
    (matched source at port 1, matched source at port 2) and using the
    port voltages and currents to compute wave amplitudes.
    """
    from scipy.special import hankel1, hankel2, h1vp, h2vp

    # ── Physical constants ────────────────────────────────────────────────────
    mu0  = 4 * np.pi * 1e-7          # H/m
    c0   = 299_792_458.0             # m/s
    eps0 = 1.0 / (mu0 * c0**2)       # F/m
    EpsR = 1.0                        # vacuum (matches original code)
    mu   = mu0
    eps  = EpsR * eps0

    d = pg      # axial gap height  (called 'd' in the LaTeX)
    b = di / 2  # outer radius  – Port 1
    a = pd / 2  # inner radius  – Port 2

    f   = freq.f                      # Hz, shape (Nf,)
    w   = 2 * np.pi * f               # rad/s
    beta = w / c0                     # propagation constant, rad/m  (β = ω/c)

    # ── r-dependent characteristic impedance (LaTeX eq. Z0) ──────────────────
    # Z0(r) = sqrt(μ/ε) * d / (2π r)
    eta = np.sqrt(mu / eps)           # wave impedance of medium (~377 Ω)

    def Z0(r):
        return eta * d / (2 * np.pi * r)

    # ── Hankel functions and their r-derivatives ──────────────────────────────
    # h1vp(0, x) = dH0^(1)/dx  and we need dH0/dr = β * dH0/dx
    #
    # scipy:
    #   hankel1(0, x)  = H0^(1)(x)
    #   hankel2(0, x)  = H0^(2)(x)
    #   h1vp(0, x)     = d/dx H0^(1)(x)   (derivative w.r.t. argument x = β r)
    #   h2vp(0, x)     = d/dx H0^(2)(x)

    def H1(x):  return hankel1(0, x)
    def H2(x):  return hankel2(0, x)
    def dH1(x): return h1vp(0, x)   # = d/dx H0^(1)(x)
    def dH2(x): return h2vp(0, x)   # = d/dx H0^(2)(x)

    # Pre-evaluate at both radii for all frequencies
    ba = beta * a   # shape (Nf,)
    bb = beta * b   # shape (Nf,)

    H1a,  H2a  = H1(ba),  H2(ba)
    H1b,  H2b  = H1(bb),  H2(bb)
    dH1a, dH2a = dH1(ba), dH2(ba)
    dH1b, dH2b = dH1(bb), dH2(bb)

    # ── Port impedances Z0(a) and Z0(b) ──────────────────────────────────────
    Z0a = Z0(a)   # scalar
    Z0b = Z0(b)   # scalar

    # Compute Z-matrix: open-circuit each port in turn
    Nf = len(f)
    Z_mat = np.zeros((Nf, 2, 2), dtype=complex)

    for k in range(Nf):
        Ipre_b = 1j / Z0b   # i/Z0(b)
        Ipre_a = 1j / Z0a   # i/Z0(a)

    # Z11, Z12: open at port 2 => I(a)=0 => B/A = -dH1a/dH2a
        Gamma_oc = -dH1a[k] / dH2a[k]
        A = 1.0 / (Ipre_b * (dH1b[k] + Gamma_oc * dH2b[k]))
        B = Gamma_oc * A
        Z_mat[k, 0, 0] = A * H1b[k] + B * H2b[k]   # Z11
        Z_mat[k, 0, 1] = A * H1a[k] + B * H2a[k]   # Z12

    # Z22, Z21: open at port 1 => I(b)=0 => B/A = -dH1b/dH2b
        Gamma_oc2 = -dH1b[k] / dH2b[k]
        A2 = -1.0 / (Ipre_a * (dH1a[k] + Gamma_oc2 * dH2a[k]))
        B2 = Gamma_oc2 * A2
        Z_mat[k, 1, 0] = A2 * H1b[k] + B2 * H2b[k]  # Z21
        Z_mat[k, 1, 1] = A2 * H1a[k] + B2 * H2a[k]  # Z22

# Conjugate to convert e^{+iwt} -> e^{-iwt} (scikit-rf convention)
    net = rf.Network(frequency=freq, z=np.conj(Z_mat), z0=z0_port)
    return net

def pin_gap_capacitance_v0(
        diameter_inner_conductor: float = 1.0423E-3, # meters, inner conductor diameter
        diameter_pin: float = 511E-6, # meters, pin diameter
        pin_gap: float = 20E-6 # meters, distance between center conductor pin faces
        ):
    
    # This is a model of the pin-gap capacitance for coaxial connectors.
    # In a coaxial connector, the pin-gap capacitance is in parallel with the excess inductance of the pin gap.
    
    # # Debugging data for 2.4 mm connectors
    # diameter_inner_conductor = 1.0423E-3
    # diameter_pin = 511E-6
    # pin_gap = 20E-6
    
    # Fundamental constants
    mu0 = 4*np.pi*1E-7 # free space permeability, N/A^2
    c = 299792458 # speed of light in vacuum, m/s
    Eps0 = 1/(mu0*c**2) # free space permittivity, F/m
    
    # Material constants, see reference below
    # Specifying Calibration Standards and Kits for Keysight Vector Network Analyzers
    # http://literature.cdn.keysight.com/litweb/pdf/5989-4840EN.pdf (accessed 08-MAY-2024)
    # EpsR = 1.000649 # relative permittivity of air (sea level and 50 % humidity), unitless
    EpsR = 1 # The simulations assumed vacuum

    # Capacitance of a parallel plate capacitor in the shape of an annulus, neglecting fringing fields
    C = EpsR*Eps0*(np.pi*(diameter_inner_conductor/2)**2-np.pi*(diameter_pin/2)**2)/pin_gap # Farad
    
    # That's all folks
    return C # Farad
    
def pin_gap_capacitance_v1(
        diameter_inner_conductor: float = 1.0423E-3, # meters, inner conductor diameter
        diameter_pin: float = 511E-6, # meters, pin diameter
        pin_gap: float = 20E-6 # meters, distance between center conductor pin faces
        ):
 
    # Start with an annular capacitor with no fringing fields
    C = pin_gap_capacitance_v0(
        diameter_inner_conductor,
        diameter_pin,
        pin_gap)
    
    # Fudge factor to get better agreement with FEM simulations for connectors with 2.4 mm female slotless connectors.
    # I just changed this by hand until the full-wave simulations agreed with the models.
    # I don't think you need this if you come up with a model that accounts for distributed effects within the pin gap and the slotless female connector (see v2 models).
    C = 0.7*C # Farad, tested for 2.4 mm connectors
        
    # That's all folks
    return C # Farad

from matplotlib import pyplot as plt
plt.rcParams['axes.formatter.useoffset'] = False # turn off y axis offset

def pin_gap_capacitance_v2(
        freq: rf.frequency.Frequency = rf.Frequency(1, 50, 50, 'GHz'), # typical frequency list
        diameter_inner_conductor: float = 1.0423E-3, # meters, inner conductor diameter
        diameter_pin: float = 511E-6, # meters, pin diameter
        pin_gap: float = 20E-6 # meters, distance between center conductor pin faces
        ):
    
    # This is a model of the pin-gap capacitance for coaxial connectors.
    # In a coaxial connector, the pin-gap capacitance is in parallel with the excess inductance of the pin gap.
    # To model the capacitance, we consider a wave propagating radially from a port around the circumference of the pin gap to a port at the surface of the male pin.
    # We then terminate the the wave with an ideal open at the face of the male pin.    
    # We can also get an inductance by putting an ideal short at the face of the male pin.
    
    # This gets about the same answer as an ideal parallel-plate calculation (v0), so I didn't end up using it.
    
    # # Data for debugging for 2.4 mm connectors
    # freq = rf.Frequency(1, 50, 50, 'GHz') # typical frequency list
    # diameter_inner_conductor = 1.0423E-3
    # diameter_pin = 511E-6
    # pin_gap = 15E-6
    
    # Model the pin gap as a radial slot
    model_2port = radial_slot(
            freq, # frequency list
            diameter_inner_conductor, # meters, inner conductor diameter
            diameter_pin, # meters, pin diameter
            pin_gap, # meters, pin gap is the distance between center conductor pin faces
            )
        
    # # Look at the S-parameters of the model
    # plt.figure()
    # model_2port.plot_s_mag(0,0,label='|S11|')
    # plt.figure()
    # model_2port.plot_s_deg(0,0,label='|S11|')
    # plt.figure()
    # model_2port.plot_s_mag(0,1,label='|S12|')
    # plt.figure(), 
    # model_2port.plot_s_deg(0,1,label='|S12|')
    
    # Terminate port 2 of the cascade with an open to estimate the capaciatance
    model_1port_C = model_2port ** rf.Circuit.Open(freq, name='open')
    
    # # Look at the S-parameters of the capacitor
    # plt.figure()
    # model_1port_C.plot_s_mag(0,0,label='|S11|')
    # model_1port_C.plot_s_deg(0,0,label='|S11|')
    
    # Get the effective capacitance
    C_eff = -1/(freq.w*model_1port_C.z.imag[:,0,0])
    
    # # Compute the analytic (parallel-plate) capaciatnce for reference
    # C_ideal = EpsR*Eps0*(np.pi*(diameter_inner_conductor/2)**2-np.pi*(diameter_pin/2)**2)/pin_gap # Farad
    
    # # Plot the effective capacitance
    # plt.figure()
    # plt.plot(freq.f*1E-9,C_eff*1E12,label='Distributed model') # effective capacitance, including distributed effects
    # plt.plot(np.array([freq.f[0], freq.f[-1]])*1E-9,np.array([C_ideal, C_ideal])*1E12,label='Parallel-plate model') # ideal capacitance
    # plt.xlabel('Frequency (GHz)')
    # plt.ylabel('Capacitance (pF)')
    # plt.legend()
    
    # # Terminate port 2 of the cascade with a short to estimate the inductance
    # model_1port_L = model_2port ** rf.Circuit.Ground(freq, name='short')
    
    # # Look at the S-parameters of the inductor
    # plt.figure()
    # model_1port_L.plot_s_mag(0,0,label='|S11|')
    # model_1port_L.plot_s_deg(0,0,label='|S11|')    

    # # Get the effective inductance
    # L_eff = model_1port_L.z.imag[:,0,0]/(freq.w)
    
    # # Compute the analytic (ideal-coax) inductance for reference
    # L_ideal = pin_gap*(mu0/(2*np.pi))*np.log(diameter_inner_conductor/diameter_pin) # Henry

    # # Plot the effective inductance
    # plt.figure()
    # plt.plot(freq.f*1E-9,L_eff*1E12,label='Distributed model') # effective inductance, including distributed effects
    # plt.plot(np.array([freq.f[0], freq.f[-1]])*1E-9,np.array([L_ideal, L_ideal])*1E12,label='Ideal-coax model') # ideal inductance
    # plt.xlabel('Frequency (GHz)')
    # plt.ylabel('Inductance (nH)')
    # plt.legend()
    
    # That's all folks
    return C_eff # Farad

def inductance_coax(a,b):
    
    # a is the inner radius of a coax in meters
    # b is the outer radius of a coax in meters
    # L is the inductance per unit length of the coax in Henries per meter
    
    # Findamental constants
    mu0 = 4*np.pi*1E-7 # free space permeability, N/A^2
    
    # Inductance of a differential length of coaxial line with perfect electrical conductors
    L = (mu0/(2*np.pi))*np.log(b/a) # H/m
    
    return L # inductance per unit length, H/m

def inductance_coax_taper(a1,a2,b1,b2,length):
    # a1 is the inner radius of a coax in meters at the beginning of the taper
    # a2 is the inner radius of a coax in meters at the end of the taper
    # b1 is the outer radius of a coax in meters at the beginning of the taper
    # b2 is the outer radius of a coax in meters at the end of the taper
    # length is the length of the taper in meters
    # L is the inductance in henries
    
    # # Data for debugging
    # freq = rf.Frequency(1, 50, 50, 'GHz') # typical frequency list
    # do = 2.4E-3 # meters, female outer conductor diameter
    # di = 1.0423E-3 # meters, female inner conductor diameter
    # fo = 15E-6 # meters, female outer chamfer length
    # fi = 50E-6 # meters, female inner chamfer length
    # dh = 530E-6 # meters, inner bore diameter
    # hl = 150E-6 # meters, inner bore depth after inner chamfer
    # rc = 0.000001, # ohm, contact resistance
    # pd = 511E-6 # meters, pin diameter
    # pg = 15E-6 # meters, pin gap
    # pr = 15E-6 # meters, pin recession (negative values indicate pin protrusion)
    # # pin gap (should yield 2.1384 pH)
    # a1 = pd/2
    # a2 = pd/2
    # b1 = di/2
    # b2 = di/2
    # length = pr    
    # # female outer chamfer (should yield 0.043594 pH)
    # a1 = di/2
    # a2 = di/2-fo
    # b1 = di/2
    # b2 = di/2
    # length = fo

    L = integrate.quad(lambda x: inductance_coax(a1+(a2-a1)*x/length,b1+(b2-b1)*x/length),0,length) # H
    # dL = L[1] # Uncertainty estimate from the numerical integral
    L = L[0] # the nominal result, H
    
    return L # inductance, H

def translate_reference_planes(
        network, # scikit-rf network object
        length_port1 = 0, # meters, distance to translate the reference plane on port 1, positive is away from network analyzer
        length_port2 = 0, # meters, distance to translate the reference plane on port 2, positive is away from network analyzer
        diameter_outer_conductor = 2.4E-3, # meters, outer conductor diameter
        diameter_inner_conductor = 1.0423E-3, # meters, inner conductor diameter
        ):
    
    # This moves the reference planes of a network
    
    # Make a representation of idealized coax
    coax_ideal = Coaxial(
        frequency=network.frequency,
        z0_port=50,
        Dint=diameter_inner_conductor,
        Dout=diameter_outer_conductor, 
        epsilon_r=1, 
        tan_delta=0, 
        sigma=1e+99)

    # Build a length of line to translate the reference plane on port 1
    translate1 = coax_ideal.line(length_port1, unit='m').inv
    
    # Build a length of line to translate the reference plane on port 2
    translate2 = coax_ideal.line(length_port2, unit='m').inv
    
    # Cascade everything together
    network_translated = translate1 ** network ** translate2
    
    # That's all folks
    return network_translated # 2-port scikit-rf network object

def pin_gap_no_cap_v0(
        freq = rf.Frequency(1, 50, 50, 'GHz'), # typical frequency list
        diameter_outer_conductor = 2.4E-3, # meters, outer conductor diameter
        diameter_inner_conductor = 1.0423E-3, # meters, inner conductor diameter
        diameter_pin = 511E-6, # meters, pin diameter
        pin_gap = 20E-6, # meters, distance between center conductor pin faces
        ):
        
    # This is a model for a pin gap between idealized coaxial test ports.
    # We model the pin gap as a lumped-element inductor that corresponds to the magentic field in the pin gap.
    # The test ports don't have any chamfers or other features.
    # We ignore the pin-gap capacitance between the faces of the idealized coax pins.
    # The model has zero electrical length.
    
    # If compared to models that have a physical length, then the the phase of the transmission and reflection will probably have poor agreement.
        
    # Mathematically, since there is no pin-cap capacitance, the model is well-behaved for any pin gap (including zero pin gap).
    # Mathematically, a handy feature of this model is that a negative pin gap is the same as the inverse of a positive pin gap. This can be useful when you have protruding pins.
    
    # Figure out the inductance of the chamfer
    L_pingap = inductance_coax_taper(
        diameter_pin/2,diameter_pin/2,
        diameter_inner_conductor/2,diameter_inner_conductor/2,
        pin_gap) # H
    
    # Make a network model with the inductance
    model = rf.Circuit.SeriesImpedance(freq, 1j*freq.w*L_pingap, 'series_impedance', z0=50)

    # That's all folks
    return model # 2-port scikit-rf network object

def pin_gap_no_cap_v1(
        freq = rf.Frequency(1, 50, 50, 'GHz'), # typical frequency list
        diameter_outer_conductor = 2.4E-3, # meters, outer conductor diameter
        diameter_inner_conductor = 1.0423E-3, # meters, inner conductor diameter
        diameter_pin = 511E-6, # meters, pin diameter
        pin_gap = 20E-6, # meters, distance between center conductor pin faces
        ):
        
    # This is a model for a pin gap between idealized coaxial test ports.
    # The test ports don't have any chamfers or other features.
    # We ignore the pin-gap capacitance between the faces of the idealized coax pins.
    # The physical length of the model is pin_gap.
    
    # We model the pin gap as a length of transmission line.
    # I figure that the shoulders of the pin gap screen out the transverse electric field, so the pin gap transmission line has the same capacitance per unit length as ideal coax.
    # On the other hand, the shoulders don't screen out the magnetic field, so the inductance per unit length is higher than regular coax.
    
    # I have not compared this model to simulations for very large pin gaps, but it probably has limited accuracy when the pin gap gets to be comparable to the pin radius.
    # The model works well for moderate pin gaps (e.g., 10 µm to 30 µm), but it doesn't work as well as a model that includes pin-gap capacitance.
    # The model also works for small, zero, and negative pin gaps, which are harder to model when including pin-gap capacitance.
    
    # Mathematically, since there is no pin-cap capacitance, the model is well-behaved for any pin gap (including zero pin gap).
    # Mathematically, a handy feature of this model is that a negative pin gap is the same as the inverse of a positive pin gap. This can be useful when you have protruding pins.
    
    # Build a model for the pin gap without the series capacitance between the faces of the pins
    coax_ideal =  Coaxial(frequency=freq, z0_port=50, Dint=diameter_inner_conductor, Dout=diameter_outer_conductor, epsilon_r=1, tan_delta=0, sigma=1e+99)
    coax_pin =    Coaxial(frequency=freq, z0_port=50, Dint=diameter_pin,             Dout=diameter_outer_conductor, epsilon_r=1, tan_delta=0, sigma=1e+99)
    coax_hybrid = DistributedCircuit(frequency=freq, z0_port=50, C=coax_ideal.C, L=coax_pin.L, R=0, G=0)
    pingap_pg = coax_hybrid.line(pin_gap, unit='m') # a length of coax
         
    # That's all folks
    return pingap_pg # 2-port scikit-rf network object

def pin_gap_with_cap_v1(
        freq = rf.Frequency(1, 50, 50, 'GHz'), # typical frequency list
        diameter_outer_conductor = 2.4E-3, # meters, outer conductor diameter
        diameter_inner_conductor = 1.0423E-3, # meters, inner conductor diameter
        diameter_pin = 511E-6, # meters, pin diameter
        pin_gap = 20E-6, # meters, distance between center conductor pin faces
        ):
        
    # This is a model for a pin gap between idealized coaxial test ports.
    # The test ports don't have any chamfers or other features.
    # We include the pin-gap capacitance between the faces of the idealized coax.
    
    # We model the pin gap as a length of transmission line that has excess inductsnce from the pin gap, but the excess inductance is in shunt with a pin gap capacitance.
    # I figure that the shoulders of the pin gap screen out the transverse electric field, so the pin gap transmission line has the same capacitance per unit length as ideal coax.
    # On the other hand, the shoulders don't screen out the magnetic field, so the inductance per unit length is higher than regular coax.
    
    # I have not compared this model to simulations for very large pin gaps, but it probably has limited accuracy when the pin gap gets to be comparable to the pin radius.
    # The model works quite well for moderate pin gaps (e.g., 10 µm to 30 µm).
    # The model also works for small pin gaps.
    # The model breaks for zero pin gap. There might be an alternate formulation that doesn't have an infinity.
    # The model doesn't make sense to consider for negative pin gaps.
    
    # Excess inductance of the pin gap
    coax_ideal = Coaxial(frequency=freq, z0_port=50, Dint=diameter_inner_conductor, Dout=diameter_outer_conductor, epsilon_r=1, tan_delta=0, sigma=1e+99)
    coax_pin = Coaxial(frequency=freq, z0_port=50, Dint=diameter_pin, Dout=diameter_outer_conductor, epsilon_r=1, tan_delta=0, sigma=1e+99)
    pingap_excess_inductance = pin_gap*(coax_pin.L-coax_ideal.L) # H
    
    # Get the impedance of the excess inductance of the pin gap
    pingap_excess_impedance = 1j*freq.w*pingap_excess_inductance # ohm
    
    # Sanity check
    # L_eff = pingap_excess_impedance/(1j*freq.w) # This looks okay
    
    # Get the impedance of the pin gap capacitance
    C = pin_gap_capacitance_v1(
        diameter_inner_conductor = diameter_inner_conductor, # meters, inner conductor diameter
        diameter_pin = diameter_pin, # meters, pin diameter
        pin_gap=pin_gap, # meters, distance between center conductor pin faces
        )
    pingap_capacitance_impedance = 1/(1j*freq.w*C)
    
    # Impedance of the capacitance in parallel with the excess impedance of the pin gap
    Z=1/(1/pingap_capacitance_impedance+1/pingap_excess_impedance) # ohm
    
    # Extract the effective excess inductance
    L_eff = Z.imag/(freq.w) # Henries
    
    # Convert to effective distributed circuit parameters in the pin gap region
    L_eff_distributed = L_eff/pin_gap # H/m
        
    # Build a model for the pin gap without the series capacitance between the faces of the pins
    coax_hybrid = DistributedCircuit(frequency=freq, z0_port=50, C=coax_ideal.C, L=coax_ideal.L+L_eff_distributed, R=0, G=0)
    pingap_pg = coax_hybrid.line(pin_gap, unit='m') # a length of coax
         
    # That's all folks
    return pingap_pg # 2-port scikit-rf network object

def pin_gap_v2(
        freq = rf.Frequency(1, 50, 50, 'GHz'), # typical frequency list
        diameter_outer_conductor = 2.4E-3, # meters, outer conductor diameter
        diameter_inner_conductor = 1.0423E-3, # meters, inner conductor diameter
        diameter_pin = 511E-6, # meters, pin diameter
        pin_gap = 20E-6, # meters, distance between center conductor pin faces
        contact_resistance = 0.000001, # ohm, contact resistance
        zero_length = False, # If true, a length of transmission line is deembedded from port 1.
        ):
        
    # This is a model for a pin gap between idealized coaxial test ports.
    # The test ports don't have any chamfers or other features.
    # The impedance of the pin-gap is accounted for with a radial slot waveguide.
    # The impedance of the pin gap converted to a per-unit-length quantity and combined with the per-unit-length impedance and admittance of coax that does not have a pin gap.
    
    # I have not compared this model to simulations for very large pin gaps, but it probably has limited accuracy when the pin gap gets to be comparable to the pin radius.
    # The model works quite well for moderate pin gaps (e.g., 10 µm to 30 µm).
    # The model also works for small pin gaps.
    # The model breaks for zero pin gap. There might be an alternate formulation that doesn't have an infinity.
    # The model doesn't make sense to consider for negative pin gaps.
    
    # # Debugging data for 2.4 mm connectors
    # freq = rf.Frequency(1, 50, 50, 'GHz') # typical frequency list
    # diameter_outer_conductor = 2.4E-3 # meters, outer conductor diameter
    # diameter_inner_conductor = 1.0423E-3 # meters, inner conductor diameter
    # diameter_pin = 511E-6 # meters, pin diameter
    # pin_gap = 15E-6 # meters, distance between center conductor pin faces
    # contact_resistance = 0.000001 # ohm, contact resistance
    # zero_length = False # If true, a length of transmission line is deembedded from port 1.
    
    # Model the pin gap as a radial slot waveguide that goes from the outer face of an ideal pin gap to the face of the female collet bore hole
    model_slot = radial_slot(
        freq, # frequency list
        diameter_inner_conductor, # meters, inner conductor diameter
        diameter_pin, # meters, pin diameter
        pin_gap, # meters, pin gap is the distance between center conductor pin faces
        )
    
    # # Build a model for the contact resistance
    # coax_ideal = Coaxial( # sci-kit rf has models for resistors and shorts as part of its coaxial transmission line medium
    #     frequency=freq,
    #     z0_port=50,
    #     Dint=diameter_inner_conductor,
    #     Dout=diameter_outer_conductor,
    #     epsilon_r=1,
    #     tan_delta=0,
    #     sigma=1e+99)
    # model_contact_resistance = coax_ideal.resistor(contact_resistance) ** coax_ideal.short()
    
    # Build a model for the contact resistance
    if contact_resistance == 0:
        model_contact_resistance = rf.circuit.Circuit.ShuntAdmittance(freq, rf.INF, name='shunt_admittance') # 1-port network with ideal short
    else:
        model_contact_resistance = rf.circuit.Circuit.ShuntAdmittance(freq, 1/contact_resistance, name='shunt_admittance') # 1-port network with resistor to ground

    # Cascade the two together
    model_cascaded = model_slot ** model_contact_resistance # The first three are two-port networks, but the last one is a one-port network, so the whole thing forms a one-port network
    
    # Convert the one-port into a series impedance
    Z = rf.Circuit.SeriesImpedance(freq, model_cascaded.z[:,0,0], 'series_impedance', z0=50) # The shunt impedance of the one-port network is a series impedance in the connector
    
    # Extract the effective resistance and inductance
    R_eff = (-1/Z.y[:,0,1]).real
    L_eff = ((-1/Z.y[:,0,1])/(1j*freq.w)).real
    
    # # Sanity check
    # # For comparison, figure out the inductance of an inductance-only model
    # L_pg = inductance_coax(diameter_pin/2,diameter_inner_conductor/2)*pin_gap # Inductance of the pin gap, H
    # # For comparison, also figure out effective inductance of an LC circuit model
    # C = pin_gap_capacitance_v0(diameter_inner_conductor, diameter_pin, pin_gap) # get the "tuned up" capacitance, F
    # Z_C = 1/(1j*freq.w*C) # Impedance of the capacitor, Ohm
    # Z_L = 1j*freq.w*L_pg # Impedance of the inductance, Ohm
    # Z_LC = 1/(1/Z_C+1/Z_L) # Impedance of the parallel combination, Ohm
    # L_eff_LC = Z_LC.imag/(freq.w) # Effective female connector inductance with pin gap capacitance but not distributed effects, H
    # # Plot the effective inductances of all three models (Heurēka! If we account for distributed effects, we don't need the factor of 0.7 in the capacitance!)
    # plt.figure()
    # plt.plot(freq.f*1E-9,L_eff_LC*1E12,label='Lumped-element model')
    # plt.plot(freq.f*1E-9,L_eff*1E12,label='Radial-slot model') # effective inductance, including distributed effects in the radial slot and the bore
    # plt.plot(np.array([freq.f[0], freq.f[-1]])*1E-9,np.array([L_pg, L_pg])*1E12,label='Inductance-only model') # ideal inductance
    # plt.xlabel('Frequency (GHz)')
    # plt.ylabel('Effective inductance (nH)')
    # plt.legend()
    
    # Convert to effective distributed circuit parameters
    R_eff_distributed = R_eff/pin_gap # ohm/m
    L_eff_distributed = L_eff/pin_gap # H/m
            
    # Build an effective distributed circuit for the "ideal length" pin gap
    coax_ideal = Coaxial( # sci-kit rf has models for resistors and shorts as part of its coaxial transmission line medium
        frequency=freq,
        z0_port=50,
        Dint=diameter_inner_conductor,
        Dout=diameter_outer_conductor,
        epsilon_r=1,
        tan_delta=0,
        sigma=1e+99)
    coax_hybrid = DistributedCircuit(frequency=freq, z0_port=50, C=coax_ideal.C, L=coax_ideal.L+L_eff_distributed, R=R_eff_distributed, G=0)
    model_pg = coax_hybrid.line(pin_gap, unit='m') # network model of the pin gap including the inner structure of the female connector
    
    # Sanity check
    # L_eff = (-1/model_pg_eff.y[:,0,1])/(1j*freq.w) # The finite length of the model makes it look smaller than the inductance of an inductance-only model.
    
    # Translate the reference planes, if needed
    # To make things easy for calibration services, we can make "zero length" half connectors.
    # This makes the air line lengths in TRL the same as the physical lengths of the outer conductors.
    # We don't want zero length if we are comparing cascaded half connectors to a simulation of a full connector
    # We don't want zero length if we are comparing cascaded half connectors to the data in IEEE 287.3-2021
    if zero_length:
        model_pg = translate_reference_planes(
            model_pg, # scikit-rf network object
            length_port1=pin_gap, # meters, distance to translate the reference plane on port 1, positive is away from network analyzer
            length_port2=0, # meters, distance to translate the reference plane on port 2, positive is away from network analyzer
            diameter_outer_conductor = diameter_outer_conductor, # meters, outer conductor diameter
            diameter_inner_conductor = diameter_inner_conductor, # meters, inner conductor diameter
            )
        
    # That's all folks
    return model_pg # 2-port scikit-rf network object

def inner_conductor_outer_chamfer_v0(
        freq = rf.Frequency(1, 50, 50, 'GHz'), # typical frequency list
        diameter_outer_conductor = 2.4E-3, # meters, outer conductor diameter
        diameter_inner_conductor = 1.0423E-3, # meters, inner conductor diameter
        length_chamfer = 15E-6, # meters, inner conductor chamfer length
        zero_length = False # if true, we get the influence of the chamfer de-embedded to the face of the pin.
        ):
    
    # This is a model of the chamfer on the outside shoulder of the center conductor of a coaxial connector.
    # The model is based on the inductance associated with the magnetic field in the space where the center conductor would be if there was no chamfer.
    # We consider the influence of the chamfer as if it were a lumped element inducance at the face of the pin. 
    # Moving from port 1 to port 2, the inner conductor is tapered inward at an angle of 45 degrees.
    # The length of the chamfer is the length along the axis of the center conductor.
    # The outer conductor diameter is constant.
    
    # Figure out the inductance of the chamfer
    L_chamfer = inductance_coax_taper(
        diameter_inner_conductor/2,diameter_inner_conductor/2-length_chamfer,
        diameter_inner_conductor/2,diameter_inner_conductor/2,
        length_chamfer)
    
    # Make a network model with the inductance
    model = rf.Circuit.SeriesImpedance(freq, 1j*freq.w*L_chamfer, 'series_impedance', z0=50)
        
    # The lumped element has zero length by default. If we were asked for finite length, we add a length of transmission line to port 1 of the model
    if not zero_length:
        model = translate_reference_planes(
            model, # scikit-rf network object
            length_port1=-length_chamfer, # meters, distance to translate the reference plane on port 1, positive is away from the network analyzer
            length_port2=0, # meters, distance to translate the reference plane on port 2, positive is away from the network analyzer
            diameter_outer_conductor = diameter_outer_conductor, # meters, outer conductor diameter
            diameter_inner_conductor = diameter_inner_conductor, # meters, inner conductor diameter
            )
        
        # Sanity check
        # L_eff = (-1/model.y[:,0,1])/(1j*freq.w) # The inductance model in Matlab said 0.043594 pH. This was ~0.043607 pH. Close enough for me.

    # That's all folks
    return model # 2-port scikit-rf network object

def inner_conductor_outer_chamfer_v1(
        freq = rf.Frequency(1, 50, 50, 'GHz'), # typical frequency list
        diameter_outer_conductor = 2.4E-3, # meters, outer conductor diameter
        diameter_inner_conductor = 1.0423E-3, # meters, inner conductor diameter
        length_chamfer = 15E-6, # meters, inner conductor chamfer length
        zero_length = False # if true, we get the influence of the chamfer de-embedded to the face of the pin.
        ):
    
    # This is a model of the chamfer on the outside shoulder of the center conductor of a coaxial connector.
    # The model is based on a tapered coaxial transmission line.
    # Moving from port 1 to port 2, the inner conductor is tapered inward at an angle of 45 degrees.
    # The length of the chamfer is the length along the axis of the center conductor.
    # The outer conductor diameter is constant.
    
    # Compared to v0 of the model, this incorporates distributed effects along the taper.
    # The distributed effects are typically negligable, so it should agree pretty well with the v0 model.
    
    # Build a model for the chamfer
    model = rf.taper.Linear(
        med=Coaxial, 
        param='Dint', 
        start=diameter_inner_conductor,
        stop=diameter_inner_conductor-length_chamfer*2,
        length=length_chamfer, 
        n_sections=max(int(np.ceil(length_chamfer/1E-6)),1), # One segment per micron, rounding up, with a minimum of one segment
        med_kw={'frequency': freq,
                'z0_port': 50,
                'Dout': diameter_outer_conductor,
                'epsilon_r': 1,
                'tan_delta': 0,
                'sigma': 1e+99}
        ).network
    
    # Sanity check
    # L_eff = (-1/model.y[:,0,1])/(1j*freq.w)
    
    # It can be convenient to consider the influence of the chamfer as if it were a lumped element network at the face of the pin.
    # We do this by de-embedding a length of ideal coax from the chamfer.
    if zero_length:
        model = translate_reference_planes(
            model, # scikit-rf network object
            length_port1=length_chamfer, # meters, distance to translate the reference plane on port 1, positive is away from the network analyzer
            length_port2=0, # meters, distance to translate the reference plane on port 2, positive is away from the network analyzer
            diameter_outer_conductor = diameter_outer_conductor, # meters, outer conductor diameter
            diameter_inner_conductor = diameter_inner_conductor, # meters, inner conductor diameter
            )
        
        # Sanity check
        # L_eff = (-1/model.y[:,0,1])/(1j*freq.w) # The inductance model in Matlab said 0.043594 pH. This was ~0.043607 pH. Close enough for me.

    # That's all folks
    return model # 2-port scikit-rf network object

def female_slotless_inner_structure_v0(
        freq = rf.Frequency(1, 50, 50, 'GHz'), # typical frequency list
        length_chamfer = 50E-6, # meters, inner conductor inner chamfer length
        diameter_hole = 530E-6, # meters, inner bore diameter
        length_hole = 150E-6, # meters, inner bore depth after inner chamfer
        diameter_pin = 511E-6, # meters, pin diameter
        contact_resistance = 0.000001, # ohm, contact resistance
        ):
    
    # A slotless collet has a chamfered inner edge to help the male pin enter the collet without damaging the face of the slotless collet.
    # After the chamfered inner edge, there is a bore that leads to the fingers of a collet.
    # The model is based on the inductance associated with the magnetic field in the space where the center conductor would be if was no inner chamfer or inner bore.
    # To model the influence of the inducaance, we place all of the inductance at the face of the pin.
    # The model haz zero electrical length.
    
    # Compute the lumped-element inductance for the inner chamfer
    L_chamfer = inductance_coax_taper(
        diameter_pin/2,diameter_pin/2,
        diameter_hole/2,diameter_hole/2+length_chamfer,
        length_chamfer)
    # Compute the lumped-element inductance for the inner bore running from the contact point to the narrowest edge of the inner chamfer
    L_bore = inductance_coax_taper(
        diameter_pin/2,diameter_pin/2,
        diameter_hole/2,diameter_hole/2,
        length_hole)
    # Total inductance
    L_total = L_chamfer+L_bore
    
    # COmpute the series impedance of the contact point and the inductances
    Z = contact_resistance + 1j*freq.w*L_total
    
    # Make a network model with the contact resistance and the inductance
    model = rf.Circuit.SeriesImpedance(freq, Z, 'series_impedance', z0=50)
    
    # Sanity check
    # L_eff = (-1/model.y[:,0,1])/(1j*freq.w)
    
    # That's all folks
    return model # 2-port scikit-rf network object

def female_slotless_inner_structure_v1(
        freq = rf.Frequency(1, 50, 50, 'GHz'), # typical frequency list
        length_chamfer = 50E-6, # meters, inner conductor inner chamfer length
        diameter_hole = 530E-6, # meters, inner bore diameter
        length_hole = 150E-6, # meters, inner bore depth after inner chamfer
        diameter_pin = 511E-6, # meters, pin diameter
        contact_resistance = 0.000001, # ohm, contact resistance
        ):
    
    # A slotless collet has a chamfered inner edge to help the male pin enter the collet without damaging the face of the slotless collet.
    # After the chamfered inner edge, there is a bore that leads to the fingers of a collet.
    
    # Our approach is to make a series impedance that accounts for the influence of the inner chamfer, inner bore, and the contact resistance of the collet fingers.
    # We will model the chamfer as a tapered transmission line.
    # We will model the bore as a length of coaxial cable.
    # We will model the contact resistance as a resistor at the end of the tiny coax cable.
    # The cascade of these three elements will be a lumped impedance with zero physical length in the model. That is, the series impedance is located at face of the female pin and takes up no axial distance.
    # The model haz zero electrical length
                
    # Build a model for the female inner chamfer
    taper_fi = rf.taper.Linear(
        med=Coaxial, 
        param='Dout', 
        start=diameter_hole+length_chamfer*2, # we start at the opening of the chamfer
        stop=diameter_hole,                   # We progress to the narrow part of the chamfer
        length=length_chamfer,                # Axial length of the chamfer
        n_sections=max(int(np.ceil(length_chamfer/1E-6)),1), # One segment per micron, rounding up, with a minimum of one segment
        med_kw={
            'frequency': freq,
            'z0_port': 50,
            'Dint': diameter_pin,
            'epsilon_r': 1,
            'tan_delta': 0,
            'sigma': 1e+99}
        ).network
    
    # Sanity check
    # L_eff_taper = (-1/taper_fi.y[:,0,1])/(1j*freq.w) # this seems a little low
    
    # Build a model for the female inner bore
    coax_micro = Coaxial( # This coax is inside the female collet.
        frequency=freq, 
        z0_port=50, 
        Dint=diameter_pin, 
        Dout=diameter_hole, 
        epsilon_r=1, 
        tan_delta=0, 
        sigma=1e+99)
    bore_hl = coax_micro.line(length_hole, unit='m') # This tiny piece of coax is so cute.
    
    # Sanity check
    # L_eff_bore = (-1/bore_hl.y[:,0,1])/(1j*freq.w) # this looks about right
    
    # Build a model for the contact resistance
    contact_rc = coax_micro.resistor(contact_resistance) ** coax_micro.short()
    
    # Make a series element out of the inner chamfer, inner bore, and contact resistance
    oneport = taper_fi ** bore_hl ** contact_rc # The first two are two-port networks, but the last one is a one-port network, so the whole thing forms a one-port network
    inner_network = rf.Circuit.SeriesImpedance(freq, oneport.z[:,0,0], 'series_impedance', z0=50) # The shunt impedance of the one-port network is a series impedance in the connector
    
    # Sanity check
    # L_eff = (-1/inner_network.y[:,0,1])/(1j*freq.w)
    
    # That's all folks
    return inner_network # 2-port scikit-rf network object

def male_inner_chamfer_v0(
        freq = rf.Frequency(1, 50, 50, 'GHz'), # typical frequency list
        diameter_outer_conductor = 2.4E-3, # meters, outer conductor diameter
        diameter_inner_conductor = 1.0423E-3, # meters, inner conductor diameter
        diameter_pin = 511E-6, # meters, pin diameter
        length_chamfer = 15E-6, # meters, male inner conductor chamfer length
        zero_length = True
        ):
    
    # This is a model of the chamfer at the base of the male pin. The chamfer connects the male pin to the face of the male center conductor.
    # Our approach is to model the inductance associated with the magnetic field that would be in the pin gap if the chamfer wasn't there.
    # Note that the inductance is negative because the chamfer displaces magnetic field.
    # To model the influence of the inducaance, we place all of the inductance at the face of the pin.
    # The wide part of the chamfer is on port 1 and the pin is on port 2.
    
    # In comparision to v1 of the model, this one is much easier to explain.
    
    # Compute the lumped-element inductance for the inner chamfer
    L_chamfer = -inductance_coax_taper(
        diameter_pin/2,diameter_pin/2,
        diameter_pin/2,diameter_pin/2+length_chamfer,
        length_chamfer)
    
    # Make a network model with the contact resistance and the inductance
    model = rf.Circuit.SeriesImpedance(freq, 1j*freq.w*L_chamfer, 'series_impedance', z0=50)
    
    # Sanity check
    # L_eff = (-1/model.y[:,0,1])/(1j*freq.w)
    
    # The lumped element has zero length by default. If we were asked for finite length, we add a length of transmission line to port 2 of the model
    if not zero_length:
        model = translate_reference_planes(
            model, # scikit-rf network object
            length_port1=0, # meters, distance to translate the reference plane on port 1, positive is away from the network analyzer
            length_port2=length_chamfer, # meters, distance to translate the reference plane on port 2, positive is away from the network analyzer
            diameter_outer_conductor = diameter_outer_conductor, # meters, outer conductor diameter
            diameter_inner_conductor = diameter_inner_conductor, # meters, inner conductor diameter
            )
    
    # That's all folks
    return model # 2-port scikit-rf network object

def male_inner_chamfer_v1(
        freq = rf.Frequency(1, 50, 50, 'GHz'), # typical frequency list
        diameter_outer_conductor = 2.4E-3, # meters, outer conductor diameter
        diameter_inner_conductor = 1.0423E-3, # meters, inner conductor diameter
        diameter_pin = 511E-6, # meters, pin diameter
        length_chamfer = 15E-6, # meters, male inner conductor chamfer length
        zero_length = True
        ):
    
    # This is a model of the chamfer at the base of the male pin. It connects the male pin to the face of the male center conductor.

    # This one is a little tricky. The taper at the base of the male pin changes the inductance per unit length along the pin,
    # but there is not much transverse electric field since the electric field of the coax is screened out by the shoulder of 
    # the center pin. As a result, the capacitance per unit length is approximately the same as ideal coax.
    
    # Compared to v0 of the model, this incorporates distributed effects along the taper.
    # The distributed effects are typically negligable, so it should agree pretty well with the v0 model.
    
    # Make more compact names to make the lambda function more readable
    do = diameter_outer_conductor
    di = diameter_inner_conductor
    pd = diameter_pin
    mi = length_chamfer
                
    # Build a model for the male inner chamfer
    coax_ideal = Coaxial( # We'll use this to get the capacitance per unit length of ideal coax
        frequency=freq, 
        z0_port=50, 
        Dint=di, 
        Dout=do, 
        epsilon_r=1, 
        tan_delta=0, 
        sigma=1e+99)
    coax_widepin = Coaxial( # We'll use this to get the inductance per unit length at the base of the male pin where it is widest
        frequency=freq, 
        z0_port=50, 
        Dint=pd+mi*2, 
        Dout=do, 
        epsilon_r=1, 
        tan_delta=0, 
        sigma=1e+99)
    coax_pin = Coaxial( # We'll use this to get the inductance per unit length where the pin is at its narrowest.
        frequency=freq, 
        z0_port=50, 
        Dint=pd, 
        Dout=do, 
        epsilon_r=1, 
        tan_delta=0, 
        sigma=1e+99)
    taper_mi = rf.taper.Taper1D( # Here we make a distributed circuit where the inductance per unit length is changing along the length of the taper.
        med=DistributedCircuit, # The medium is a transmission line with distributed circuit parameters RLGC
        param='L', # We will sweep the inductance per unit length along the taper, but hold the other parameters constant
        start=coax_widepin.L, # At the beginning of the taper, the pin is wide so there is less inductance
        stop=coax_pin.L, # At the end of the taper, the pin is narrow so there is more inductance
        length = mi, # The length of the taper in the axial direction of the coax
        n_sections = max(int(np.ceil(mi/1E-6)),1), # One segment per micron, rounding up, with a minimum of one segment
        f = lambda x: np.log((pd+(1-x)*mi*2)/(pd+mi*2))/np.log(pd/(pd+mi*2)), # This takes care of the logarithmic dependence of the inductance on the pin diameter
        f_is_normed=True,
        med_kw={
            'frequency': freq, 
            'z0_port': 50, 
            'C':coax_ideal.C, # The transverse E field doesn't reach into the pin gap, so we hold C constant
            'R':0,
            'G':0}
        ).network
    
    # Sanity check
    # L_eff_taper_mi = (-1/taper_mi.y[:,0,1])/(1j*freq.w)
    
    # It can be convenient to consider the influence of the chamfer as if it were a lumped-element network at the face of the pin.
    # We do this by de-embedding a length of coax from the chamfer. Since the chamfer is in the pin gap, we need to de-embed a length of coax that is like the pin gap.
    # The chamfer is after the face of the pin, so we remove the length of coax from port 2 of the taper model.
    if zero_length:
        
        # Make a network that represents how the chamfer would behave if it was just a length of ideal-diameter pin
        line_segment = pin_gap_no_cap_v1(
            freq = freq, # typical frequency list
            diameter_outer_conductor = diameter_outer_conductor, # meters, outer conductor diameter
            diameter_inner_conductor = diameter_inner_conductor, # meters, inner conductor diameter
            diameter_pin = diameter_pin, # meters, pin diameter
            pin_gap = length_chamfer, # meters, distance between center conductor pin faces
            )
        
        # Sanity check
        # L_eff_line_segment = (-1/line_segment.y[:,0,1])/(1j*freq.w)
        
        # De-embed the ideal pin from the tapered pin
        taper_mi = taper_mi ** line_segment.inv # de-embed the length of line from port 2 by right-multiplying with the inverse
        
        # Sanity check
        # L_eff = (-1/taper_mi.y[:,0,1])/(1j*freq.w) # this looks about right
    
    # That's all folks
    return taper_mi  # 2-port scikit-rf network object

@loop_for_uncertainty_propagation
def connector_full_female_slotless_with_cap_v1(
        freq = rf.Frequency(1, 50, 50, 'GHz'), # Typical frequency list
        do = 2.4E-3, # meters, outer conductor diameter
        di = 1.0423E-3, # meters, inner conductor diameter
        fo = 15E-6, # meters, female outer chamfer length
        fi = 50E-6, # meters, female inner chamfer length
        dh = 530E-6, # meters, female inner bore diameter
        hl = 150E-6, # meters, female inner bore depth after inner chamfer
        rc = 0.000001, # ohm, contact resistance
        pd = 511E-6, # meters, pin diameter
        mo = 15E-6, # meters, male outer chamfer length
        mi = 0.1E-6, # meters, male inner chamfer length
        pg = 20E-6, # meters, pin gap
        orientation = 1, # Connector orientation
        zero_length = True, # If True, then deembed the physical lenght of the connector with a length of ideal coax
        ):
    
    # Here we build a compact model of a 2.4 mm female slotless connector on port 1 with a 2.4 mm male connector on port 2.
    # This doesn't help with half connectors, but it does illustrate that compact models are an accurate representation of mated connectors.
    # The S-parameters can be compared to full-wave simulations or to Figs. 8, 9, 12, and 13 from IEEE Std 287.3-2021.
    
    # We break up the connectors into several parts.
    # We start with the female-inner-conductor outer-shoulder chamfer and end with the same for the male.
    # The rest of the connector we break up the connector pair into three parts. The first is the effective face of the female center conductor, the second is the pin gap, and the third is the effective face of the male connector.
    # Next, we approximate each section as a lumped-element series impedance.
    # Next, we put these three impedances series.
    # Next, we put the pin-gap capacitance in parallel with the three series impedances.
    # Next, we compute the impedance of the parallel combination.
    # Next, we divide the impedance by the length of the pin gap to come up with an impedance per unit length.
    # Finally, we model the system as length of coax with the capacitance per unit length of regular coax, and the impedance per unit length of regular coax plus the extra effective impedance that we calculated.
    # Finally, we cascade the chamfers with the effective pin gap.
    
    # Build a model for the female-inner-conductor outer-shoulder chamfer
    chamfer_female = inner_conductor_outer_chamfer_v1(
        freq = freq, # Frequency list
        diameter_outer_conductor = do, # meters, outer conductor diameter
        diameter_inner_conductor = di, # meters, inner conductor diameter
        length_chamfer = fo, # meters, inner conductor chamfer length
        zero_length = False # if true, we get the influence of the chamfer de-embedded to the face of the pin
        )
    
    # Sanity check
    # L_eff = -1/chamfer_female.y[:,0,1]/(1j*freq.w)
    
    # Build a model for the female inner chamfer, inner bore, and contact resistance. It is a 2-port network with a frequency-dependent complex series impedance.
    female_inner_model = female_slotless_inner_structure_v1(
        freq = freq, # Frequency list
        length_chamfer = fi, # meters, inner conductor chamfer length
        diameter_hole = dh, # meters, inner bore diameter
        length_hole = hl, # meters, inner bore depth after inner chamfer
        diameter_pin = pd, # meters, pin diameter
        contact_resistance = rc, # ohm, contact resistance
        )

    # Convert the network model to a series impedance
    female_inner_impedance = -1/female_inner_model.y[:,0,1] # get the impedance from a diagonal element of the admittance-parameter representation of the network (Y12)
    
    # Sanity check - it should look almost like an inductance-only model
    # L_eff = female_half_impedance/(1j*freq.w) # this seems a little low. I think the inner chamfer needs to get checked.
    
    # Excess inductance of the pin gap
    coax_ideal = Coaxial(frequency=freq, z0_port=50, Dint=di, Dout=do, epsilon_r=1, tan_delta=0, sigma=1e+99)
    coax_pin = Coaxial(frequency=freq, z0_port=50, Dint=pd, Dout=do, epsilon_r=1, tan_delta=0, sigma=1e+99)
    pingap_excess_inductance = pg*(coax_pin.L-coax_ideal.L) # H
    
    # Get the impedance of the excess inductance of the pin gap
    pingap_excess_impedance = 1j*freq.w*pingap_excess_inductance # ohm
    
    # Sanity check - it should look exactly like an inductance-only model
    # L_eff = pingap_excess_impedance/(1j*freq.w) # This looks okay
    
    # Get the impedance of the male inner chamfer
    male_inner_model = male_inner_chamfer_v1(
        freq = freq, # Frequency list
        diameter_outer_conductor = do, # meters, outer conductor diameter
        diameter_inner_conductor = di, # meters, inner conductor diameter
        diameter_pin = pd, # meters, pin diameter
        length_chamfer = mi, # meters, male inner conductor chamfer length
        zero_length=True
        )
    male_inner_impedance = -1/male_inner_model.y[:,0,1] # get the impedance from a diagonal element of the admittance-parameter representation of the network
    
    # Sanity check - it should look almost like an inductance-only model
    # L_eff = male_inner_chamfer_v1_impedance/(1j*freq.w) # This looks okay
    
    # Add the three impedances in series
    series_elements_impedance = female_inner_impedance + pingap_excess_impedance + male_inner_impedance
    
    # Sanity check - it should look almost like an inductance-only model
    # L_eff = series_elements_impedance/(1j*freq.w)
    
    # Get the impedance of the pin gap capacitance
    C = pin_gap_capacitance_v1(
        diameter_inner_conductor = di, # meters, inner conductor diameter
        diameter_pin = pd, # meters, pin diameter
        pin_gap=pg, # meters, distance between center conductor pin faces
        )
    pingap_capacitance_impedance = 1/(1j*freq.w*C)
    
    # Impedance of the capacitance in parallel with the series of other impedances
    Z=1/(1/pingap_capacitance_impedance+1/series_elements_impedance) # ohm
    
    # Extract the effective resistance
    R_eff = Z.real
    
    # Extract the effective excess inductance
    L_eff = Z.imag/(freq.w) # Henries
    
    # Convert to effective distributed circuit parameters in the pin gap region
    R_eff_distributed = R_eff/pg # ohm/m
    L_eff_distributed = L_eff/pg # H/m
            
    # Model the mated connectors as a transmission line with a modified inductance and resistance per unit length
    # coax_hybrid = DistributedCircuit(frequency=freq, z0_port=50, C=coax_ideal.C, L=coax_ideal.L+L_eff_distributed, R=0, G=0)
    coax_hybrid = DistributedCircuit(frequency=freq, z0_port=50, C=coax_ideal.C, L=coax_ideal.L+L_eff_distributed, R=R_eff_distributed, G=0)
    model = coax_hybrid.line(pg, unit='m')
    
    # Build a model for the male-inner-conductor outer-shoulder chamfer
    chamfer_male = inner_conductor_outer_chamfer_v1(
        freq = freq, # Frequency list
        diameter_outer_conductor = do, # meters, outer conductor diameter
        diameter_inner_conductor = di, # meters, inner conductor diameter
        length_chamfer = mo, # meters, inner conductor chamfer length
        zero_length = False # if true, we get the influence of the chamfer de-embedded to the face of the pin
        )
    
    # Cascade the chamfers, which we are treating as outside the pin gap.
    full_connector = chamfer_female ** model ** chamfer_male
    
    # Translate the reference planes, if needed
    # Just as a check, we can de-embed to the center of the pin gap.
    # We don't want zero length if we are comparing cascaded half connectors to a simulation of a full connector
    # We don't want zero length if we are comparing cascaded half connectors to the data in IEEE 287.3-2021
    if zero_length:
        full_connector = translate_reference_planes(
            full_connector, # scikit-rf network object
            length_port1=fo+pg/2, # meters, distance to translate the reference plane on port 1, positive is away from network analyzer
            length_port2=mo+pg/2, # meters, distance to translate the reference plane on port 2, positive is away from network analyzer
            diameter_outer_conductor = do, # meters, outer conductor diameter
            diameter_inner_conductor = di, # meters, inner conductor diameter
            )
        
    # Flip the ports if needed
    if orientation == 2:
        model = model.flipped()
    
    # That's all folks
    return full_connector # 2-port scikit-rf network object

@loop_for_uncertainty_propagation
def connector_full_female_slotless_with_cap_v2(
        freq = rf.Frequency(1, 50, 50, 'GHz'), # Typical frequency list
        do = 2.4E-3, # meters, outer conductor diameter
        di = 1.0423E-3, # meters, inner conductor diameter
        fo = 15E-6, # meters, female outer chamfer length
        fi = 50E-6, # meters, female inner chamfer length
        dh = 530E-6, # meters, female inner bore diameter
        hl = 150E-6, # meters, female inner bore depth after inner chamfer
        rc = 0.000001, # ohm, contact resistance
        pd = 511E-6, # meters, pin diameter
        mo = 15E-6, # meters, male outer chamfer length
        mi = 0.1E-6, # meters, male inner chamfer length
        pg = 20E-6, # meters, pin gap
        orientation = 1, # Connector orientation
        zero_length = True, # If True, then deembed the physical lenght of the connector to the middle of the pin gap
        ):
       
    # Here we build a compact model of a "full connector" with a 2.4 mm female slotless connector on port 1 with a 2.4 mm male connector on port 2.
    # This doesn't help with half connectors, but it does illustrate that compact models are an accurate representation of mated connectors.
    # The S-parameters can be compared to full-wave simulations or to Figs. 8, 9, 12, and 13 from IEEE Std 287.3-2021.
    
    # The main improvement of v2 over v1 is that it gets rid of the fudge-factor on the pin-gap capacitance.
    # The fudge factor is eliminated by adding a radial slot waveguide that improves accounting for distributed effects.
    
    # We start by modeling the outer chamfer of the female center conductor as in other models.
    # Next, we consider the gap between the face of the female pin and the face of the pin of an ideal coax connecter.
    # We treat the gap between these faces as a radial slot waveguide with two ports and consider a wave that travels radially between the ports.
    # One port is at the outer face of the pin gap and the other port is at the face a cylinder with diameter and axis aligned with the inner bore of the female connector
    # We divide the radial slot waveguie into discreet segments and cascade them to come up with the S-parameters between the ports.
    # Next, we consider a lumped-element inductance that accounts for the magnetic fields near the female inner chamfer, in the space of the female-bore cylinder between the pin faces, and in the space taken up by the male inner chamfer.
    # Next, we model the region between the female pin face and the female contact point as a micro coax.
    # Next, we model the pin contact as a contact resistance.
    # Finally, we cascade the two-port network of the radial waveguide, the two-port network of the serires inductance, the two-port network of the micro coax, and the one-port network of the pin contact.
    # We then convert the one-port network that represents this cascade as a series impedance, which is considered to be the impedance between the faces of the female and male pin.
    # We convert the series impedance into effective resistance and inductance per unit length, them combine these with the usual distributed circuit parameters of coax to come up with a model of the pin gap that includes the inner structure of the female connector.
    # We end by modeling the outer chamfer of the male center conductor as in other models.

    
    # Build a model for the female-inner-conductor outer-shoulder chamfer
    model_chamfer_female = inner_conductor_outer_chamfer_v1(
        freq, # Frequency list
        do, # meters, outer conductor diameter
        di, # meters, inner conductor diameter
        fo, # meters, inner conductor chamfer length
        zero_length = False # if true, we get the influence of the chamfer de-embedded to the face of the pin
        )
    
    # Model the pin gap as a radial slot waveguide that goes from the outer face of an ideal pin gap to the face of the female collet bore hole
    model_slot = radial_slot_analytic(
        freq, # frequency list
        di, # meters, inner conductor diameter
        dh, # meters, pin diameter
        pg, # meters, pin gap is the distance between center conductor pin faces
        )
    
    # Compute the lumped-element inductances between the radial slot and the female bore between the pin faces
    L_corner = inductance_coax_taper(pd/2,pd/2,dh/2,dh/2,pg) # in the pin gap, there is magnetic field between the face of the male pin and face of the female collet bore hole.
    L_chamfer_fi = inductance_coax_taper(dh/2,dh/2,dh/2,dh/2+fi,fi) # the female inner chamfer adds inductance by creating space for magnetic fields
    L_chamfer_mi = -inductance_coax_taper(pd/2,pd/2,dh/2,dh/2+mi,mi)  # the male inner chamfer removes inductance by taking up space that would otherwise be filled with magnetic fields
    L_combo = L_corner+L_chamfer_fi+L_chamfer_mi
    
    # Turn the lumped element inductances into series impedance network models
    model_corner = rf.Circuit.SeriesImpedance(freq, 1j*freq.w*L_combo, 'series_impedance', z0=50)
    
    # Build a model for the female inner bore
    coax_micro = Coaxial( # This coax is inside the female collet.
        frequency=freq, 
        z0_port=50, 
        Dint=pd, 
        Dout=dh, 
        epsilon_r=1, 
        tan_delta=0, 
        sigma=1e+99) 
    model_hl = coax_micro.line(hl+fi, unit='m') # This tiny piece of coax is so cute.
    
    # Sanity check
    # L_eff_bore = (-1/model_hl.y[:,0,1])/(1j*freq.w) # this looks about right
    
    # Build a model for the contact resistance
    model_rc = coax_micro.resistor(rc) ** coax_micro.short()
    
    # Cascade everything together
    model_cascaded = model_slot ** model_corner ** model_hl ** model_rc # The first three are two-port networks, but the last one is a one-port network, so the whole thing forms a one-port network
    
    # Convert the one-port into a series impedance
    Z = rf.Circuit.SeriesImpedance(freq, model_cascaded.z[:,0,0], 'series_impedance', z0=50) # The shunt impedance of the one-port network is a series impedance in the connector
    
    # Extract the effective resistance and inductance
    R_eff = (-1/Z.y[:,0,1]).real
    L_eff = ((-1/Z.y[:,0,1])/(1j*freq.w)).real
    
    # # Sanity check
    # # For comparison, figure out the inductance of an inductance-only model
    # L_bore = inductance_coax(pd/2,dh/2)*(hl+fi) # Inductance of the bore in the female slotless connector, H
    # L_pg = inductance_coax(pd/2,di/2)*pg # Inductance of the pin gap, H
    # L_all = L_bore + L_chamfer_fi + L_chamfer_mi + L_pg # Female connector inductance without pin gap capacitance or distributed effects, H
    # # For comparison, also figure out effective inductance of an LC circuit model
    # C = pin_gap_capacitance_v1(di, dh, pg) # get the "tuned up" capacitance, F
    # Z_C = 1/(1j*freq.w*C) # Impedance of the capacitor, Ohm
    # Z_L = 1j*freq.w*L_all # Impedance of the inductance, Ohm
    # Z_LC = 1/(1/Z_C+1/Z_L) # Impedance of the parallel combination, Ohm
    # L_eff_LC = Z_LC.imag/(freq.w) # Effective female connector inductance with pin gap capacitance but not distributed effects, H
    # # Plot the effective inductances of all three models (Heurēka! If we account for distributed effects, we don't need the factor of 0.7 in the capacitance!)
    # plt.figure()
    # plt.plot(freq.f*1E-9,L_eff*1E12,label='Distributed model') # effective inductance, including distributed effects in the radial slot and the bore
    # plt.plot(np.array([freq.f[0], freq.f[-1]])*1E-9,np.array([L_all, L_all])*1E12,label='Inductance-only model') # ideal inductance
    # plt.plot(freq.f*1E-9,L_eff_LC*1E12,label='Lumped-element model')
    # plt.xlabel('Frequency (GHz)')
    # plt.ylabel('Inductance (nH)')
    # plt.legend()
    
    # Convert to effective distributed circuit parameters
    R_eff_distributed = R_eff/pg # ohm/m
    L_eff_distributed = L_eff/pg # H/m
            
    # Build an effective distributed circuit for the "ideal length" pin gap
    coax_ideal = Coaxial( # We'll use this to get the capacitance and inductnce per unit length of ideal coax
        frequency=freq, 
        z0_port=50, 
        Dint=di, 
        Dout=do, 
        epsilon_r=1, 
        tan_delta=0, 
        sigma=1e+99)
    coax_hybrid = DistributedCircuit(frequency=freq, z0_port=50, C=coax_ideal.C, L=coax_ideal.L+L_eff_distributed, R=R_eff_distributed, G=0)
    model_pg_eff = coax_hybrid.line(pg, unit='m') # network model of the pin gap including the inner structure of the female connector
    
    # Sanity check
    # L_eff = (-1/model_pg_eff.y[:,0,1])/(1j*freq.w) # The finite length of the model makes it look smaller than the inductance of an inductance-only model.
    
    # Build a model for the male-inner-conductor outer-shoulder chamfer
    model_chamfer_male = inner_conductor_outer_chamfer_v1(
        freq = freq, # Frequency list
        diameter_outer_conductor = do, # meters, outer conductor diameter
        diameter_inner_conductor = di, # meters, inner conductor diameter
        length_chamfer = mo, # meters, inner conductor chamfer length
        zero_length = False # if true, we get the influence of the chamfer de-embedded to the face of the pin
        )
    
    # Put the chamfer, the pin gap with capacitance, the "tune-up" pin gap, and the male outer chamfer in series
    half_connector = model_chamfer_female ** model_pg_eff ** model_chamfer_male
    
    # Translate the reference planes, if needed
    # To make things easy for calibration services, we can make "zero length" half connectors.
    # This makes the air line lengths in TRL the same as the physical lengths of the outer conductors.
    # We don't want zero length if we are comparing cascaded half connectors to a simulation of a full connector
    # We don't want zero length if we are comparing cascaded half connectors to the data in IEEE 287.3-2021
    if zero_length:
        half_connector = translate_reference_planes(
            half_connector, # scikit-rf network object
            length_port1=fo+pg/2, # meters, distance to translate the reference plane on port 1, positive is away from network analyzer
            length_port2=mo+pg/2, # meters, distance to translate the reference plane on port 2, positive is away from network analyzer
            diameter_outer_conductor = do, # meters, outer conductor diameter
            diameter_inner_conductor = di, # meters, inner conductor diameter
            )
  
    # Flip the ports if needed
    if orientation == 2:
        half_connector = half_connector.flipped()
        
    # That's all folks
    return half_connector # 2-port scikit-rf network object

@loop_for_uncertainty_propagation
def connector_half_male_v0(
        freq = rf.Frequency(1, 50, 50, 'GHz'), # Typical frequency list
        do = 2.4E-3, # meters, outer conductor diameter
        di = 1.0423E-3, # meters, inner conductor diameter
        mo = 15E-6, # meters, male outer chamfer length
        mi = 15E-6, # meters, male inner chamfer length
        pd = 511E-6, # meters, pin diameter
        pr = 20E-6, # meters, pin recession (negative values indicate pin protrusion)
        orientation = 1, # Connector orientation
        zero_length = True, # If True, then deembed the physical lenght of the connector with a length of ideal coax
        ):
    
    # This is a half-connector model for a 2.4 mm male connector.
    
    # We model the connector by figuring out the inductance associated with the features of the connector.
    # We place all the inductance in series at the reference plane.
    # This model does not include pin-gap capacitance.
    
    # One of the drawbacks of this model is that the phase of the S-parameters of a full conector depends
    # on the location of the reference plane between two half connectors. This happens because all the inductance is at the reference plane.
    
    # # Debugging data for 2.4 mm connectors
    # freq = rf.Frequency(1, 50, 50, 'GHz') # Typical frequency list
    # do = 2.4E-3 # meters, outer conductor diameter
    # di = 1.0423E-3 # meters, inner conductor diameter
    # mo = 15E-6 # meters, male outer chamfer length
    # mi = 0.1E-6 # meters, male inner chamfer length
    # pd = 511E-6 # meters, pin diameter
    # pr = 0E-6 # meters, pin recession (negative values indicate pin protrusion)
    # orientation = 1 # Connector orientation
    # zero_length = True # If True, then deembed the physical lenght of the connector with a length of ideal coax
        
    # Build a model for the male-inner-conductor outer-shoulder chamfer
    outer_chamfer = inner_conductor_outer_chamfer_v0(
        freq, # frequency list
        do, # meters, outer conductor diameter
        di, # meters, inner conductor diameter
        mo, # meters, inner conductor chamfer length
        zero_length = True,
        )
    
    # Sanity check - it should look like an inductance-only model when zero-length is true for the outer chamfer
    # L_eff = (-1/outer_chamfer.y[:,0,1])/(1j*freq.w) # An analytic model says 0.043594 pH, this gets 0.043608 pH. Close enough.
    
    # Build a model for the male inner chamfer
    inner_chamfer = male_inner_chamfer_v0(
        freq, # frequency list
        do, # meters, outer conductor diameter
        di, # meters, inner conductor diameter
        pd, # meters, pin diameter
        mi, # meters, male inner conductor chamfer length
        zero_length = True, # We are going to model the full length of the pin gap next, so we don't want the length of the taper here.
        )
    
    # Sanity check - it should look like an inductance-only model when zero-length is true for the inner chamfer
    # L_eff = (-1/inner_chamfer.y[:,0,1])/(1j*freq.w) # An analytic model says -0.086388 pH, this gets -0.08633 pH. Close enough.
    
    # Build a model for the pin gap
    pingap_pg = pin_gap_no_cap_v0(
        freq = freq, # frequency list
        diameter_outer_conductor = do, # meters, outer conductor diameter
        diameter_inner_conductor = di, # meters, inner conductor diameter
        diameter_pin = pd, # meters, pin diameter
        pin_gap=pr, # meters, difference between specified pin recession and the ideal pin gap
        )
    
    # Sanity check - it should look like an inductance-only model when zero-length is true for the inner chamfer
    # L_eff = (-1/pingap_pg.y[:,0,1])/(1j*freq.w) # An analytic model says -0.086388 pH, this gets -0.08633 pH. Close enough.
    
    # Put the outer chamfer, inner chamfer, and pin gap in series
    half_connector = outer_chamfer ** inner_chamfer ** pingap_pg
    
    # Translate the reference planes, if needed
    # To make things easy for calibration services, we can make "zero length" half connectors.
    # This makes the air line lengths in TRL the same as the physical lengths of the outer conductors.
    # We don't want zero length if we are comparing cascaded half connectors to a simulation of a full connector.
    # We don't want zero length if we are comparing cascaded half connectors to the data in IEEE 287.3-2021.
    # By default, an inductance-only model has zero length. To give it length, we add an ideal transmission line on port one, leaving the inductance at the reference plane.
    if not zero_length:
        half_connector = translate_reference_planes(
            half_connector, # scikit-rf network object
            length_port1=-(mo+pr), # meters, distance to translate the reference plane on port 1, positive is away from network analyzer
            length_port2=0, # meters, distance to translate the reference plane on port 2, positive is away from network analyzer
            diameter_outer_conductor = do, # meters, outer conductor diameter
            diameter_inner_conductor = di, # meters, inner conductor diameter
            )
        
        # Sanity check - it should look like an inductance-only model if Zero-length is true
        # L_eff = (-1/half_connector.y[:,0,1])/(1j*freq.w) # An analytic model says XXX pH. This gets XXX pH.
  
    # Flip the ports if needed
    if orientation == 2:
        half_connector = half_connector.flipped()
    
    # # Look at the S-parameters
    # plt.figure(1), plt.clf()
    # half_connector.plot_s_mag(1,0,label='S21 magnitude')
    # half_connector.plot_s_mag(0,1,label='S12 magnitude')
    # plt.xlabel('Frequency (GHz)')    
    # plt.figure(2), plt.clf()
    # half_connector.plot_s_mag(0,0,label='S11 magnitude')
    # half_connector.plot_s_mag(1,1,label='S22 magnitude')
    # plt.xlabel('Frequency (GHz)')        
    # plt.figure(3), plt.clf()
    # half_connector.plot_s_deg(1,0,label='S21 phase')
    # half_connector.plot_s_deg(0,1,label='S12 phase')
    # plt.xlabel('Frequency (GHz)')    
    # plt.figure(4), plt.clf()
    # half_connector.plot_s_deg(0,0,label='S11 phase')
    # half_connector.plot_s_deg(1,1,label='S22 phase')
    # plt.xlabel('Frequency (GHz)')
    
    # That's all folks
    return half_connector # 2-port scikit-rf network object

@loop_for_uncertainty_propagation
def connector_half_male_v1(
        freq = rf.Frequency(1, 50, 50, 'GHz'), # Typical frequency list
        do = 2.4E-3, # meters, outer conductor diameter
        di = 1.0423E-3, # meters, inner conductor diameter
        mo = 15E-6, # meters, male outer chamfer length
        mi = 15E-6, # meters, male inner chamfer length
        pd = 511E-6, # meters, pin diameter
        pr = 20E-6, # meters, pin recession (negative values indicate pin protrusion)
        orientation = 1, # Connector orientation
        zero_length = True, # If True, then deembed the physical lenght of the connector with a length of ideal coax
        ):

    # This is a half-connector model for a 2.4 mm male connector.
    
    # This includes distributed effects in the tapers and the pin gap.
    # This does not include a pin-gap capacitance.
    
    # # Debugging data for 2.4 mm connectors
    # freq = rf.Frequency(1, 50, 50, 'GHz') # Typical frequency list
    # do = 2.4E-3 # meters, outer conductor diameter
    # di = 1.0423E-3 # meters, inner conductor diameter
    # mo = 15E-6 # meters, male outer chamfer length
    # mi = 0.1E-6 # meters, male inner chamfer length
    # pd = 511E-6 # meters, pin diameter
    # pr = 0E-6 # meters, pin recession (negative values indicate pin protrusion)
    # orientation = 1 # Connector orientation
    # zero_length = True # If True, then deembed the physical lenght of the connector with a length of ideal coax
        
    # Build a model for the male-inner-conductor outer-shoulder chamfer
    outer_chamfer = inner_conductor_outer_chamfer_v1(
        freq = freq, # frequency list
        diameter_outer_conductor = do, # meters, outer conductor diameter
        diameter_inner_conductor = di, # meters, inner conductor diameter
        length_chamfer = mo, # meters, inner conductor chamfer length
        zero_length = False,
        )
    
    # Sanity check - it should look like an inductance-only model when zero-length is true for the outer chamfer
    # L_eff = (-1/outer_chamfer.y[:,0,1])/(1j*freq.w) # An analytic model says 0.043594 pH, this gets 0.043608 pH. Close enough.
    
    # Build a model for the male inner chamfer
    inner_chamfer = male_inner_chamfer_v1(
        freq = freq, # frequency list
        diameter_outer_conductor = do, # meters, outer conductor diameter
        diameter_inner_conductor = di, # meters, inner conductor diameter
        diameter_pin = pd, # meters, pin diameter
        length_chamfer = mi, # meters, male inner conductor chamfer length
        zero_length = True, # We are going to model the full length of the pin gap next, so we don't want the length of the taper here.
        )
    
    # Sanity check - it should look like an inductance-only model when zero-length is true for the inner chamfer
    # L_eff = (-1/inner_chamfer.y[:,0,1])/(1j*freq.w) # An analytic model says -0.086388 pH, this gets -0.08633 pH. Close enough.
    
    # Build a model for the pin gap
    pingap_pg = pin_gap_no_cap_v1(
        freq = freq, # frequency list
        diameter_outer_conductor = do, # meters, outer conductor diameter
        diameter_inner_conductor = di, # meters, inner conductor diameter
        diameter_pin = pd, # meters, pin diameter
        pin_gap=pr, # meters, difference between specified pin recession and the ideal pin gap
        )
    
    # # Look at the S-parameters
    # plt.figure(1), plt.clf()
    # pingap_pg.plot_s_mag(1,0,label='S21 magnitude')
    # pingap_pg.plot_s_mag(0,1,label='S12 magnitude')
    # plt.xlabel('Frequency (GHz)')    
    # plt.figure(2), plt.clf()
    # pingap_pg.plot_s_mag(0,0,label='S11 magnitude')
    # pingap_pg.plot_s_mag(1,1,label='S22 magnitude')
    # plt.xlabel('Frequency (GHz)')        
    # plt.figure(3), plt.clf()
    # pingap_pg.plot_s_deg(1,0,label='S21 phase')
    # pingap_pg.plot_s_deg(0,1,label='S12 phase')
    # plt.xlabel('Frequency (GHz)')    
    # plt.figure(4), plt.clf()
    # pingap_pg.plot_s_deg(0,0,label='S11 phase')
    # pingap_pg.plot_s_deg(1,1,label='S22 phase')
    # plt.xlabel('Frequency (GHz)')
    
    # Put the outer chamfer, inner chamfer, and pin gap in series
    half_connector = outer_chamfer ** inner_chamfer ** pingap_pg
    
    # Translate the reference planes, if needed
    # To make things easy for calibration services, we can make "zero length" half connectors.
    # This makes the air line lengths in TRL the same as the physical lengths of the outer conductors.
    # We don't want zero length if we are comparing cascaded half connectors to a simulation of a full connector
    # We don't want zero length if we are comparing cascaded half connectors to the data in IEEE 287.3-2021
    if zero_length:
        half_connector = translate_reference_planes(
            half_connector, # scikit-rf network object
            length_port1=mo+pr, # meters, distance to translate the reference plane on port 1, positive is away from network analyzer
            length_port2=0, # meters, distance to translate the reference plane on port 2, positive is away from network analyzer
            diameter_outer_conductor = do, # meters, outer conductor diameter
            diameter_inner_conductor = di, # meters, inner conductor diameter
            )
        
        # Sanity check - it should look like an inductance-only model if Zero-length is true
        # L_eff = (-1/half_connector.y[:,0,1])/(1j*freq.w) # An analytic model says -0.042794 pH. This gets -0.04273 pH. Close enough.
  
    # Flip the ports if needed
    if orientation == 2:
        half_connector = half_connector.flipped()
    
    # # Look at the S-parameters
    # plt.figure(1), plt.clf()
    # half_connector.plot_s_mag(1,0,label='S21 magnitude')
    # half_connector.plot_s_mag(0,1,label='S12 magnitude')
    # plt.xlabel('Frequency (GHz)')    
    # plt.figure(2), plt.clf()
    # half_connector.plot_s_mag(0,0,label='S11 magnitude')
    # half_connector.plot_s_mag(1,1,label='S22 magnitude')
    # plt.xlabel('Frequency (GHz)')        
    # plt.figure(3), plt.clf()
    # half_connector.plot_s_deg(1,0,label='S21 phase')
    # half_connector.plot_s_deg(0,1,label='S12 phase')
    # plt.xlabel('Frequency (GHz)')    
    # plt.figure(4), plt.clf()
    # half_connector.plot_s_deg(0,0,label='S11 phase')
    # half_connector.plot_s_deg(1,1,label='S22 phase')
    # plt.xlabel('Frequency (GHz)')
    
    # # Get the impedance
    # Z12 = -1/half_connector.y[:,0,1] # series impedance
    # Z21 = -1/half_connector.y[:,1,0] # series impedance
    
    # That's all folks
    return half_connector # 2-port scikit-rf network object

@loop_for_uncertainty_propagation
def connector_half_female_slotless_no_cap_v0(
        freq = rf.Frequency(1, 50, 50, 'GHz'), # Typical frequency list
        do = 2.4E-3, # meters, female outer conductor diameter
        di = 1.0423E-3, # meters, female inner conductor diameter
        fo = 15E-6, # meters, female outer chamfer length
        fi = 50E-6, # meters, female inner chamfer length
        dh = 530E-6, # meters, inner bore diameter
        hl = 150E-6, # meters, inner bore depth after inner chamfer
        rc = 0.000001, # ohm, contact resistance
        pd = 511E-6, # meters, pin diameter
        pr = 20E-6, # meters, pin recession (negative values indicate pin protrusion)
        orientation = 1, # Connector orientation
        zero_length = True, # If True, then deembed the physical lenght of the connector with a length of ideal coax
        ):
        
    # This is a half-connector model for a 2.4 mm female slotless half connector.
    
    # We model the connector by figuring out the inductance associated with the features of the connector.
    # We place all the inductance in series at the reference plane.
    # This model does not include pin-gap capacitance.
    
    # One of the drawbacks of this model is that the phase of the S-parameters of a full conector depends
    # on the location of the reference plane between two half connectors. This happens because all the inductance is at the reference plane.
    
    # # Debugging data for 2.4 mm connectors
    # freq = rf.Frequency(1, 50, 50, 'GHz') # Typical frequency list
    # do = 2.4E-3 # meters, female outer conductor diameter
    # di = 1.0423E-3 # meters, female inner conductor diameter
    # fo = 15E-6 # meters, female outer chamfer length
    # fi = 50E-6 # meters, female inner chamfer length
    # dh = 530E-6 # meters, inner bore diameter
    # hl = 150E-6 # meters, inner bore depth after inner chamfer
    # rc = 0.000001 # ohm, contact resistance
    # pd = 511E-6 # meters, pin diameter
    # pr = 15E-6 # meters, pin recession (negative values indicate pin protrusion)
    # orientation = 1 # Connector orientation
    # zero_length = True # If True, then deembed the physical lenght of the connector with a length of ideal coax
        
    # Build a model for the male-inner-conductor outer-shoulder chamfer
    outer_chamfer = inner_conductor_outer_chamfer_v0(
       freq, # frequency list
        do, # meters, outer conductor diameter
        di, # meters, inner conductor diameter
        fo, # meters, inner conductor chamfer length
        zero_length = True,
        )
    
    # Sanity check - it should look like an inductance-only model when zero-length is true for the outer chamfer
    # L_eff = (-1/outer_chamfer.y[:,0,1])/(1j*freq.w) # An analytic model says XXX pH, this gets XXX pH.
    
    # Build a model for the female inner chamfer, bore, and contact resistance
    inner_structure = female_slotless_inner_structure_v0(
        freq, # typical frequency list
        fi, # meters, inner conductor inner chamfer length
        dh, # meters, inner bore diameter
        hl, # meters, inner bore depth after inner chamfer
        pd, # meters, pin diameter
        rc, # ohm, contact resistance
        )
    
    # Sanity check - it should look like an inductance-only model when zero-length is true for the inner chamfer
    # L_eff = (-1/inner_chamfer.y[:,0,1])/(1j*freq.w) # An analytic model says XXX pH, this gets XXX pH.
    
    # Build a model for the pin gap
    pingap_pg = pin_gap_no_cap_v0(
        freq, # frequency list
        do, # meters, outer conductor diameter
        di, # meters, inner conductor diameter
        pd, # meters, pin diameter
        pr, # meters, difference between specified pin recession and the ideal pin gap
        )
    
    # Sanity check - it should look like an inductance-only model when zero-length is true for the inner chamfer
    # L_eff = (-1/pingap_pg.y[:,0,1])/(1j*freq.w) # An analytic model says XXX pH, this gets XXX pH.
    
    # Put the outer chamfer, inner chamfer, and pin gap in series
    half_connector = outer_chamfer ** inner_structure ** pingap_pg
    
    # Translate the reference planes, if needed
    # To make things easy for calibration services, we can make "zero length" half connectors.
    # This makes the air line lengths in TRL the same as the physical lengths of the outer conductors.
    # We don't want zero length if we are comparing cascaded half connectors to a simulation of a full connector.
    # We don't want zero length if we are comparing cascaded half connectors to the data in IEEE 287.3-2021.
    # By default, an inductance-only model has zero length. To give it length, we add an ideal transmission line on port one, leaving the inductance at the reference plane.
    if not zero_length:
        half_connector = translate_reference_planes(
            half_connector, # scikit-rf network object
            length_port1=-(fo+pr), # meters, distance to translate the reference plane on port 1, positive is away from network analyzer
            length_port2=0, # meters, distance to translate the reference plane on port 2, positive is away from network analyzer
            diameter_outer_conductor = do, # meters, outer conductor diameter
            diameter_inner_conductor = di, # meters, inner conductor diameter
            )
        
        # Sanity check - it should look like an inductance-only model if Zero-length is true
        # L_eff = (-1/half_connector.y[:,0,1])/(1j*freq.w) # An analytic model says XXX pH. This gets XXX pH.
  
    # Flip the ports if needed
    if orientation == 2:
        half_connector = half_connector.flipped()
    
    # # Look at the S-parameters
    # plt.figure(1), plt.clf()
    # half_connector.plot_s_mag(1,0,label='S21 magnitude')
    # half_connector.plot_s_mag(0,1,label='S12 magnitude')
    # plt.xlabel('Frequency (GHz)')    
    # plt.figure(2), plt.clf()
    # half_connector.plot_s_mag(0,0,label='S11 magnitude')
    # half_connector.plot_s_mag(1,1,label='S22 magnitude')
    # plt.xlabel('Frequency (GHz)')        
    # plt.figure(3), plt.clf()
    # half_connector.plot_s_deg(1,0,label='S21 phase')
    # half_connector.plot_s_deg(0,1,label='S12 phase')
    # plt.xlabel('Frequency (GHz)')    
    # plt.figure(4), plt.clf()
    # half_connector.plot_s_deg(0,0,label='S11 phase')
    # half_connector.plot_s_deg(1,1,label='S22 phase')
    # plt.xlabel('Frequency (GHz)')
    
    # That's all folks
    return half_connector # 2-port scikit-rf network object

@loop_for_uncertainty_propagation
def connector_half_female_slotless_no_cap_v1(
        freq = rf.Frequency(1, 50, 50, 'GHz'), # Typical frequency list
        do = 2.4E-3, # meters, female outer conductor diameter
        di = 1.0423E-3, # meters, female inner conductor diameter
        fo = 15E-6, # meters, female outer chamfer length
        fi = 50E-6, # meters, female inner chamfer length
        dh = 530E-6, # meters, inner bore diameter
        hl = 150E-6, # meters, inner bore depth after inner chamfer
        rc = 0.000001, # ohm, contact resistance
        pd = 511E-6, # meters, pin diameter
        pr = 20E-6, # meters, pin recession (negative values indicate pin protrusion)
        orientation = 1, # Connector orientation
        zero_length = True, # If True, then deembed the physical lenght of the connector with a length of ideal coax
        ):
        
    # This is a half-connector model for a 2.4 mm female slotless half connector.
    
    # This includes distributed effects in the tapers, the bore, and the pin gap.
    # This does not include pin-gap capacitance.
    
    # Build a model for the female-inner-conductor outer-shoulder chamfer
    chamfer = inner_conductor_outer_chamfer_v1(
        freq = freq, # Frequency list
        diameter_outer_conductor = do, # meters, outer conductor diameter
        diameter_inner_conductor = di, # meters, inner conductor diameter
        length_chamfer = fo, # meters, inner conductor chamfer length
        zero_length = False # if true, we get the influence of the chamfer de-embedded to the face of the pin
        )
            
    # Build a model for the inner chamfer, inner bore, and contact resistance
    inner_network = female_slotless_inner_structure_v1(
        freq = freq, # Frequency list
        length_chamfer = fi, # meters, inner conductor chamfer length
        diameter_hole = dh, # meters, inner bore diameter
        length_hole = hl, # meters, inner bore depth after inner chamfer
        diameter_pin = pd, # meters, pin diameter
        contact_resistance = rc, # ohm, contact resistance
        )
    
    # Build a model for the pin gap
    pin_gap = pin_gap_no_cap_v1(
        freq = freq, # Frequency list
        diameter_outer_conductor = do, # meters, outer conductor diameter
        diameter_inner_conductor = di, # meters, inner conductor diameter
        diameter_pin = pd, # meters, pin diameter
        pin_gap=pr, # meters, distance between center conductor pin faces
        )
    
    # Cascade everything together
    half_connector = rf.cascade_list([
        chamfer,
        inner_network,
        pin_gap,
        ])
    
    # Translate the reference planes, if needed
    # To make things easy for calibration services, we can make "zero length" half connectors.
    # This makes the air line lengths in TRL the same as the physical lengths of the outer conductors.
    # We don't want zero length if we are comparing cascaded half connectors to a simulation of a full connector
    # We don't want zero length if we are comparing cascaded half connectors to the data in IEEE 287.3-2021
    if zero_length:
        half_connector = translate_reference_planes(
            half_connector, # scikit-rf network object
            length_port1=fo+pr, # meters, distance to translate the reference plane on port 1, positive is away from network analyzer
            length_port2=0, # meters, distance to translate the reference plane on port 2, positive is away from network analyzer
            diameter_outer_conductor = do, # meters, outer conductor diameter
            diameter_inner_conductor = di, # meters, inner conductor diameter
            )
  
    # Flip the ports if needed
    if orientation == 2:
        half_connector = half_connector.flipped()
        
    # That's all folks
    return half_connector # 2-port scikit-rf network object

@loop_for_uncertainty_propagation
def connector_full_female_slotless_without_cap_v0(
        freq = rf.Frequency(1, 50, 50, 'GHz'), # Typical frequency list
        do = 2.4E-3,      # meters, outer conductor diameter
        di = 1.0423E-3,   # meters, inner conductor diameter
        mo = 15E-6,       # meters, male outer chamfer length
        mi = 15E-6,       # meters, male inner chamfer length
        fo = 15E-6,       # meters, female outer chamfer length
        fi = 50E-6,       # meters, female inner chamfer length
        dh = 530E-6,      # meters, female inner bore diameter
        hl = 150E-6,      # meters, female inner bore depth after inner chamfer
        rc = 0.000001,    # ohm, contact resistance
        pd = 511E-6,      # meters, pin diameter
        pm = 20E-6,       # meters, male pin recession (negative values indicate pin protrusion)
        pf = 20E-6,       # meters, female pin recession (negative values indicate pin protrusion)
        orientation = 1,  # Connector orientation
        zero_length = True, # If True, then deembed the physical length of the connector with a length of ideal coax
        ):
 
    # Here we build a model of a full 2.4 mm connector by cascading a male half connector
    # and a female slotless half connector.
    # The male half connector is modeled with connector_half_male_v0.
    # The female slotless half connector is modeled with connector_half_female_slotless_no_cap_v0.
    # Neither half connector includes pin-gap capacitance.
    # The male pin recession is set by pm and the female pin recession is set by pf.
    # The total pin gap seen by the mated connector pair is pm + pf.
 
    # Build the male half connector model
    # orientation=2 so that the connector face (pin side) is on port 1,
    # facing inward toward the junction, and the ideal-coax side is on port 2.
    model_male = connector_half_male_v0(
        freq        = freq,
        do          = do,
        di          = di,
        mo          = mo,
        mi          = mi,
        pd          = pd,
        pr          = pm,          # male pin recession
        orientation = 2,           # connector face toward the junction
        zero_length = zero_length,
        )
 
    # Build the female slotless half connector model
    # orientation=1 so that the ideal-coax side is on port 1 and the
    # connector face (pin side) is on port 2, facing inward toward the junction.
    model_female = connector_half_female_slotless_no_cap_v0(
        freq        = freq,
        do          = do,
        di          = di,
        fo          = fo,
        fi          = fi,
        dh          = dh,
        hl          = hl,
        rc          = rc,
        pd          = pd,
        pr          = pf,          # female pin recession
        orientation = 1,           # connector face toward the junction
        zero_length = zero_length,
        )
 
    # Cascade the two half connectors to form the full connector
    full_connector = model_male ** model_female
 
    # Flip the ports if needed
    if orientation == 2:
        full_connector = full_connector.flipped()
 
    # That's all folks
    return full_connector # 2-port scikit-rf network object

@loop_for_uncertainty_propagation
def connector_half_female_slotless_with_cap_v1(
        freq = rf.Frequency(1, 50, 50, 'GHz'), # typical frequency list
        do = 2.4E-3, # meters, female outer conductor diameter
        di = 1.0423E-3, # meters, female inner conductor diameter
        fo = 15E-6, # meters, female outer chamfer length
        fi = 50E-6, # meters, female inner chamfer length
        dh = 530E-6, # meters, inner bore diameter
        hl = 150E-6, # meters, inner bore depth after inner chamfer
        rc = 0.000001, # ohm, contact resistance
        pd = 511E-6, # meters, pin diameter
        pg_ideal = 15E-6, # meters, ideal pin gap
        pr = 20E-6, # meters, pin recession (negative values indicate pin protrusion)
        orientation = 1, # Connector orientation
        zero_length=True, # If True, then deembed the physical lenght of the connector with a length of ideal coax
        ):
    
    # This is a half-connector model for a 2.4 mm female slotless half connector.

    # This includes distributed effects in the tapers, the bore, and the pin gap.
    # This also includes the effect of pin-gap capacitance.
    
    # We start by figuring out the network for a female slotless connector in series with an ideal-male connector with the two separated by an "ideal" pin gap.
    # To make the effective pin gap larger than the ideal pin gap, we cascade an inductance-only model of a pin gap that has positive length.
    # To make the effective pin gap smaller than the ideal pin gap, we cascade an inductance-only model of a pin gap that has negative length.
    # This will be most accurate for pin gaps near the "ideal" pin gap.
    
    # The model begins with the chamfer on the outer-shoulder of the female inner conductor.
    # Next, we estimate the impedance that in is parallel with the pin gap capacitance.
    # This impedance includes the series combination of the inner structure of the female center conductor and the excess inductance of the pin gap. It is mostly inductive, but there is a contact resistance and some distributed effects too.
    # Next, we estimate the pin gap capacitance
    # Next, we compute the impedance of the pin-gap capacitance in parallel with the resistance-inductance network
    # Next, we build an effective distributed inductance out of the parallel capacitance and inductance by dividing the parallel combination by the length of the pin gap.
    # Next, we model the system as length of coax with the capacitance per unit length of regular coax, and the impedance per unit length of regular coax plus the extra effective impedance that we calculated.
    # Finally, we adjust the length of the pin gap to match the requested pin gap by cascading an inductance-only model of the pin gap.
    
    # Build a model for the female-inner-conductor outer-shoulder chamfer
    chamfer_female = inner_conductor_outer_chamfer_v1(
        freq = freq, # Frequency list
        diameter_outer_conductor = do, # meters, outer conductor diameter
        diameter_inner_conductor = di, # meters, inner conductor diameter
        length_chamfer = fo, # meters, inner conductor chamfer length
        zero_length = False # if true, we get the influence of the chamfer de-embedded to the face of the pin
        )

    # Build a model for the inner chamfer, inner bore, and contact resistance
    female_inner_model = female_slotless_inner_structure_v1(
        freq = freq, # Frequency list
        length_chamfer = fi, # meters, inner conductor chamfer length
        diameter_hole = dh, # meters, inner bore diameter
        length_hole = hl, # meters, inner bore depth after inner chamfer
        diameter_pin = pd, # meters, pin diameter
        contact_resistance = rc, # ohm, contact resistance
        )
    # Convert the network model to a series impedance
    female_inner_impedance = -1/female_inner_model.y[:,0,1] # get the impedance from a diagonal element of the admittance-parameter representation of the network (Y12)
    
    # Model the excess inductance of an ideal pin gap
    coax_ideal = Coaxial(frequency=freq, z0_port=50, Dint=di, Dout=do, epsilon_r=1, tan_delta=0, sigma=1e+99)
    coax_pin = Coaxial(frequency=freq, z0_port=50, Dint=pd, Dout=do, epsilon_r=1, tan_delta=0, sigma=1e+99)
    pingap_excess_inductance = pg_ideal*(coax_pin.L-coax_ideal.L) # H
    
    # Convert the excess inductance to a series impedance
    pingap_excess_impedance = 1j*freq.w*pingap_excess_inductance # ohm
    
    # Add the impedance of the female collet internal structure to the excess impedance of the pin gap
    series_elements_impedance = female_inner_impedance + pingap_excess_impedance
    
    # Get the impedance of the pin gap capacitance
    C = pin_gap_capacitance_v1(
        diameter_inner_conductor = di, # meters, inner conductor diameter
        diameter_pin = pd, # meters, pin diameter
        pin_gap=pg_ideal, # meters, distance between center conductor pin faces
        )
    pingap_capacitance_impedance = 1/(1j*freq.w*C)
    
    # Put the pin gap capacitance in parallel with the other elements to make an effective series impedance
    Z=1/(1/pingap_capacitance_impedance+1/series_elements_impedance) # ohm
    
    # Extract the effective resistance
    R_eff = Z.real
    
    # Extract the effective excess inductance
    L_eff = Z.imag/(freq.w) # Henries
    
    # Convert to effective distributed circuit parameters
    R_eff_distributed = R_eff/pg_ideal # ohm/m
    L_eff_distributed = L_eff/pg_ideal # H/m
            
    # Build an effective distributed circuit for the "ideal length" pin gap
    coax_hybrid = DistributedCircuit(frequency=freq, z0_port=50, C=coax_ideal.C, L=coax_ideal.L+L_eff_distributed, R=R_eff_distributed, G=0)
    ideal_pin_gap = coax_hybrid.line(pg_ideal, unit='m')
    
    # Sanity check
    # L_eff = (-1/ideal_pin_gap.y[:,0,1])/(1j*freq.w) # this seems a little low. I think the inner chamfer needs to get checked.
    
    # Make a second pin-gap model to tune up the length of the pin gap
    tune_up_pin_gap = pin_gap_no_cap_v1(
        freq = freq, # Frequency list
        diameter_outer_conductor = do, # meters, outer conductor diameter
        diameter_inner_conductor = di, # meters, inner conductor diameter
        diameter_pin = pd, # meters, pin diameter
        pin_gap=pr-pg_ideal, # meters, difference between specified pin recession and the ideal pin gap
        )

    # Sanity check
    # L_eff = (-1/tune_up_pin_gap.y[:,0,1])/(1j*freq.w) # this seems a little low. I think the inner chamfer needs to get checked.
    
    # Put the chamfer, the pin gap with capacitance, and the "tune up" pin gap in series
    half_connector = chamfer_female ** ideal_pin_gap ** tune_up_pin_gap
    
    # Translate the reference planes, if needed
    # To make things easy for calibration services, we can make "zero length" half connectors.
    # This makes the air line lengths in TRL the same as the physical lengths of the outer conductors.
    # We don't want zero length if we are comparing cascaded half connectors to a simulation of a full connector
    # We don't want zero length if we are comparing cascaded half connectors to the data in IEEE 287.3-2021
    if zero_length:
        half_connector = translate_reference_planes(
            half_connector, # scikit-rf network object
            length_port1=fo+pr, # meters, distance to translate the reference plane on port 1, positive is away from network analyzer
            length_port2=0, # meters, distance to translate the reference plane on port 2, positive is away from network analyzer
            diameter_outer_conductor = do, # meters, outer conductor diameter
            diameter_inner_conductor = di, # meters, inner conductor diameter
            )
  
    # Flip the ports if needed
    if orientation == 2:
        half_connector = half_connector.flipped()
        
    # That's all folks
    return half_connector # 2-port scikit-rf network object

@loop_for_uncertainty_propagation
def connector_half_female_slotless_v2(
        freq = rf.Frequency(1, 50, 50, 'GHz'), # typical frequency list
        do = 2.4E-3, # meters, female outer conductor diameter
        di = 1.0423E-3, # meters, female inner conductor diameter
        fo = 15E-6, # meters, female outer chamfer length
        fi = 50E-6, # meters, female inner chamfer length
        dh = 530E-6, # meters, inner bore diameter
        hl = 150E-6, # meters, inner bore depth after inner chamfer
        rc = 0.000001, # ohm, contact resistance
        pd = 511E-6, # meters, pin diameter
        pg_ideal = 15E-6, # meters, ideal pin gap
        pr = 20E-6, # meters, pin recession (negative values indicate pin protrusion)
        orientation = 1, # Connector orientation
        zero_length=True, # If True, then deembed the physical lenght of the connector with a length of ideal coax
        ):
       
    # This is a half-connector model for a 2.4 mm female slotless half connector.
    # The main improvement of v2 over v1 is that it gets rid of the fudge-factor on the capacitance.
    # The fudge factor is eliminated by adding a radial slot waveguide that improves accounting for distributed effects.
    
    # We start by modeling the outer chamfer of the female centerconductor as in other models.
    # Next, we consider the gap between the face of the female pin and the face of the pin of an ideal coax connecter.
    # We treat the gap between these faces as a radial slot waveguide with two ports and consider a wave that travels radially between the ports.
    # One port is at the outer face of the pin gap and the other port is at the face a cylinder with diameter and axis aligned with the inner bore of the female connector
    # We divide the radial slot waveguie into discreet segments and cascade them to come up with the S-parameters between the ports.
    # Next, we consider a lumped-element inductance that accounts for the magnetic fields near the female inner chamfer and in the space of the female-bore cylinder between the pin faces.
    # Next, we model the region between the female pin face and the female contact point as a micro coax.
    # Next, we model the pin contact as a contact resistance.
    # Finally, we cascade the -two-port network of the radial waveguide, the two-port network of the serires inductance, the two-port network of the micro coax, and the one-port network of the pin contact.
    # We then convert the one-port network that represents this cascade as a series impedance, which is considered to be the impedance between the faces of the female and male pin.
    # We convert the series impedance into effective resistance and inductance per unit length, them combine these with the usual distributed circuit parameters of coax to come up with a model of the pin gap that includes the inner structure of the female connector.
    # Next, we adjust the pin recession of the half connector model by cascading a model of a pin gap that makes up the difference between the ideal pin gap and the specified pin recession.
    
    # # Data for debugging for 2.4 mm connector
    # freq = rf.Frequency(1, 50, 50, 'GHz') # typical frequency list
    # do = 2.4E-3 # meters, female outer conductor diameter
    # di = 1.0423E-3 # meters, female inner conductor diameter
    # fo = 15E-6 # meters, female outer chamfer length
    # fi = 50E-6 # meters, female inner chamfer length
    # dh = 530E-6 # meters, inner bore diameter
    # hl = 150E-6 # meters, inner bore depth after inner chamfer
    # rc = 0.000001, # ohm, contact resistance
    # pd = 511E-6 # meters, pin diameter
    # pg_ideal = 15E-6 # meters, ideal pin gap
    # pr = 20E-6 # meters, pin recession (negative values indicate pin protrusion)
    # orientation = 1 # Connector orientation
    # zero_length=True # If True, then deembed the physical lenght of the connector with a length of ideal coax
    
    # Build a model for the female-inner-conductor outer-shoulder chamfer
    model_chamfer_female = inner_conductor_outer_chamfer_v1(
        freq, # Frequency list
        do, # meters, outer conductor diameter
        di, # meters, inner conductor diameter
        fo, # meters, inner conductor chamfer length
        zero_length = False # if true, we get the influence of the chamfer de-embedded to the face of the pin
        )
    
    # Model the pin gap as a radial slot waveguide that goes from the outer face of an ideal pin gap to the face of the female collet bore hole
    model_slot = radial_slot_analytic(
        freq, # frequency list
        di, # meters, inner conductor diameter
        dh, # meters, pin diameter
        pg_ideal, # meters, pin gap is the distance between center conductor pin faces
        z0_port=50,
        )
    
    # Compute the lumped-element inductances between the radial slot and the female bore between the pin faces
    L_corner = inductance_coax_taper(pd/2,pd/2,dh/2,dh/2,pg_ideal)
    L_chamfer = inductance_coax_taper(dh/2,dh/2,dh/2,dh/2+fi,fi)
    L_combo = L_corner+L_chamfer
    
    # Turn the lumped element inductances into series impedance network models
    model_corner = rf.Circuit.SeriesImpedance(freq, 1j*freq.w*L_combo, 'series_impedance', z0=50)
    
    # Build a model for the female inner bore
    coax_micro = Coaxial( # This coax is inside the female collet.
        frequency=freq, 
        z0_port=50, 
        Dint=pd, 
        Dout=dh, 
        epsilon_r=1, 
        tan_delta=0, 
        sigma=1e+99) 
    model_hl = coax_micro.line(hl+fi, unit='m') # This tiny piece of coax is so cute.
    
    # Sanity check
    # L_eff_bore = (-1/model_hl.y[:,0,1])/(1j*freq.w) # this looks about right
    
    # Build a model for the contact resistance
    model_rc = coax_micro.resistor(rc) ** coax_micro.short()
    
    # Cascade everything together
    model_cascaded = model_slot ** model_corner ** model_hl ** model_rc # The first three are two-port networks, but the last one is a one-port network, so the whole thing forms a one-port network
    
    # Convert the one-port into a series impedance
    Z = rf.Circuit.SeriesImpedance(freq, model_cascaded.z[:,0,0], 'series_impedance', z0=50) # The shunt impedance of the one-port network is a series impedance in the connector
    
    # Extract the effective resistance and inductance
    R_eff = (-1/Z.y[:,0,1]).real
    L_eff = ((-1/Z.y[:,0,1])/(1j*freq.w)).real
    
    # # Sanity check
    # # For comparison, figure out the inductance of an inductance-only model
    # L_bore = inductance_coax(pd/2,dh/2)*(hl+fi) # Inductance of the bore in the female slotless connector, H
    # L_pg_ideal = inductance_coax(pd/2,di/2)*pg_ideal # Inductance of the pin gap, H
    # L_all = L_bore + L_chamfer + L_pg_ideal # Female connector inductance without pin gap capacitance or distributed effects, H    
    # # For comparison, also figure out effective inductance of an LC circuit model
    # C = pin_gap_capacitance_v1(di, dh, pg_ideal) # get the "tuned up" capacitance, F
    # Z_C = 1/(1j*freq.w*C) # Impedance of the capacitor, Ohm
    # Z_L = 1j*freq.w*L_all # Impedance of the inductance, Ohm
    # Z_LC = 1/(1/Z_C+1/Z_L) # Impedance of the parallel combination, Ohm
    # L_eff_LC = Z_LC.imag/(freq.w) # Effective female connector inductance with pin gap capacitance but not distributed effects, H
    # # Plot the effective inductances of all three models (Heurēka! If we account for distributed effects, we don't need the factor of 0.7 in the capacitance!)
    # plt.figure()
    # plt.plot(freq.f*1E-9,L_eff*1E12,label='Distributed model') # effective inductance, including distributed effects in the radial slot and the bore
    # plt.plot(np.array([freq.f[0], freq.f[-1]])*1E-9,np.array([L_all, L_all])*1E12,label='Inductance-only model') # ideal inductance
    # plt.plot(freq.f*1E-9,L_eff_LC*1E12,label='Lumped-element model')
    # plt.xlabel('Frequency (GHz)')
    # plt.ylabel('Inductance (nH)')
    # plt.legend()
    
    # Convert to effective distributed circuit parameters
    R_eff_distributed = R_eff/pg_ideal # ohm/m
    L_eff_distributed = L_eff/pg_ideal # H/m
            
    # Build an effective distributed circuit for the "ideal length" pin gap
    coax_ideal = Coaxial( # We'll use this to get the capacitance and inductnce per unit length of ideal coax
        frequency=freq, 
        z0_port=50, 
        Dint=di, 
        Dout=do, 
        epsilon_r=1, 
        tan_delta=0, 
        sigma=1e+99)
    coax_hybrid = DistributedCircuit(frequency=freq, z0_port=50, C=coax_ideal.C, L=coax_ideal.L+L_eff_distributed, R=R_eff_distributed, G=0)
    model_pg_ideal_eff = coax_hybrid.line(pg_ideal, unit='m') # network model of the pin gap including the inner structure of the female connector
    
    # Sanity check
    # L_eff = (-1/model_pg_ideal_eff.y[:,0,1])/(1j*freq.w) # The finite length of the model makes it look smaller than the inductance of an inductance-only model.
    
    # Make a second pin-gap model to tune up the length of the pin gap
    model_tune_up_pin_gap = pin_gap_no_cap_v1(
        freq = freq, # Frequency list
        diameter_outer_conductor = do, # meters, outer conductor diameter
        diameter_inner_conductor = di, # meters, inner conductor diameter
        diameter_pin = pd, # meters, pin diameter
        pin_gap=pr-pg_ideal, # meters, difference between specified pin recession and the ideal pin gap
        )
    
    # Put the chamfer, the pin gap with capacitance, and the "tune-up" pin gap in series
    half_connector = model_chamfer_female ** model_pg_ideal_eff ** model_tune_up_pin_gap
    
    # Translate the reference planes, if needed
    # To make things easy for calibration services, we can make "zero length" half connectors.
    # This makes the air line lengths in TRL the same as the physical lengths of the outer conductors.
    # We don't want zero length if we are comparing cascaded half connectors to a simulation of a full connector
    # We don't want zero length if we are comparing cascaded half connectors to the data in IEEE 287.3-2021
    if zero_length:
        half_connector = translate_reference_planes(
            half_connector, # scikit-rf network object
            length_port1=fo+pr, # meters, distance to translate the reference plane on port 1, positive is away from network analyzer
            length_port2=0, # meters, distance to translate the reference plane on port 2, positive is away from network analyzer
            diameter_outer_conductor = do, # meters, outer conductor diameter
            diameter_inner_conductor = di, # meters, inner conductor diameter
            )
  
    # Flip the ports if needed
    if orientation == 2:
        half_connector = half_connector.flipped()
        
    # That's all folks
    return half_connector # 2-port scikit-rf network object
   

@loop_for_uncertainty_propagation
def standard_airline_MF(
        freq = rf.Frequency(1, 50, 50, 'GHz'), # typical frequency list
        M_do = 2.4E-3, # meters, male outer conductor diameter
        M_di = 1.0423E-3, # meters, male inner conductor diameter
        M_mo = 15E-6, # meters, male male outer chamfer length
        M_mi = .1E-6, # meters, male male inner chamfer length
        M_pd = 511E-6, # meters, male pin diameter
        M_pr = 20E-6, # meters, male pin recession (negative values indicate pin protrusion)
        M_zero_length = True, # male refrence plane location, if True, then deembed the physical lenght of the connector with a length of ideal coax        
        L_do = 2.4E-3, # meters, transmission line outer conductor diameter
        L_di = 1.0423E-3, # meters, transmission line inner conductor diameter
        L_length = 20E-3, # meters, transmission line length
        F_do = 2.4E-3, # meters, female connector outer conductor diameter
        F_di = 1.0423E-3, # meters, female inner conductor diameter
        F_fo = 15E-6, # meters, female outer chamfer length
        F_fi = 50E-6, # meters, female inner chamfer length
        F_dh = 530E-6, # meters, female inner bore diameter
        F_hl = 150E-6, # meters, female inner bore depth after inner chamfer
        F_rc = 0.000001, # ohm, female contact resistance
        F_pd = 511E-6, # meters, female pin diameter of male mating pin
        F_pg_ideal = 15E-6, # meters, female ideal pin gap
        F_pr = 20E-6, # meters, female pin recession (negative values indicate pin protrusion)
        F_zero_length=True, # female refrence plane location, if True then deembed the physical lenght of the connector with a length of ideal coax        
        ):
    
    # This is a model for a 2.4 mm air line with a male half connector on port 1 and a slotless female hlaf connector on port 2

    # Make the male half connector model for port 1 of the air line
    model_half_connector_port1 = connector_half_male_v1(
        freq = freq,
        pr = M_pr, # meters, pin recession (negative values indicate pin protrusion)
        orientation = 2, # Connector orientation. 1 means the ideal-coax side of the half connector is on port 1 and the "connector" is on port 2. Orientation 2 is the other way.
        zero_length = M_zero_length, # If True, then deembed the physical length of the connector with a length of ideal coax
        )
    
    # Make a model for an ideal air line (lossless and exactly 50 ohm)
    medium = Coaxial(
        frequency=freq,
        z0_port=50, 
        Dint=L_di, # meters, inner conductor diameter
        Dout=L_do, # meters, outer conductor diameter
        epsilon_r=1, 
        tan_delta=0, 
        sigma=1e+99)
    model_line = medium.line(L_length, unit='m')
    
    # Make the female half connector model for port 2 of the air line
    model_half_connector_port2 = connector_half_female_slotless_v2(
        freq = freq,
        pr = F_pr, # meters, pin recession (negative values indicate pin protrusion)
        orientation = 1, # Connector orientation. 1 means the ideal-coax side of the half connector is on port 1 and the "connector" is on port 2. Orientation 2 is the other way.
        zero_length = F_zero_length, # If True, then deembed the physical length of the connector with a length of ideal coax
        )

    # Cascade the models
    model = rf.cascade_list([
                model_half_connector_port1,
                model_line,
                model_half_connector_port2,
                ])

    # That's all folks
    return model # 2-port scikit-rf network object

@loop_for_uncertainty_propagation
def standard_offset_short_M(
        freq = rf.Frequency(1, 50, 50, 'GHz'), # typical frequency list
        M_do = 2.4E-3, # meters, male outer conductor diameter
        M_di = 1.0423E-3, # meters, male inner conductor diameter
        M_mo = 15E-6, # meters, male male outer chamfer length
        M_mi = .1E-6, # meters, male male inner chamfer length
        M_pd = 511E-6, # meters, male pin diameter
        M_pr = 20E-6, # meters, male pin recession (negative values indicate pin protrusion)
        M_zero_length = True, # male refrence plane location, if True, then deembed the physical lenght of the connector with a length of ideal coax        
        L_do = 2.4E-3, # meters, transmission line outer conductor diameter
        L_di = 1.0423E-3, # meters, transmission line inner conductor diameter
        L_length = 20E-3, # meters, transmission line length
        ):
    
    # This is a model for a 2.4 mm offset short with a male half connector

    # Make the half connector model for port 1 of the air line
    model_half_connector = connector_half_male_v1(
        freq = freq, # Frequency list
        do = M_do, # meters, outer conductor diameter
        di = M_di, # meters, inner conductor diameter
        mo = M_mo, # meters, male outer chamfer length
        mi = M_mi, # meters, male inner chamfer length
        pd = M_pd, # meters, pin diameter
        pr = M_pr, # meters, pin recession (negative values indicate pin protrusion)
        orientation = 2, # Connector orientation. 1 means the ideal-coax side of the half connector is on port 1 and the "connector" is on port 2. Orientation 2 is the other way.
        zero_length = M_zero_length, # If True, then deembed the physical length of the connector with a length of ideal coax
        )
    
    # Make a model for an ideal air line (lossless and exactly 50 ohm)
    medium = Coaxial(
            freq = freq, # Frequency list
            z0_port=50, 
            Dint=L_di, # meters, inner conductor diameter
            Dout=L_do, # meters, outer conductor diameter
            epsilon_r=1, 
            tan_delta=0, 
            sigma=1e+99)
    model_line = medium.line(L_length, unit='m')
    
    # Make a model for an ideal short
    model_short = rf.Circuit.Ground(freq, name='short')
    
    # Cascade the models
    model = rf.cascade_list([
                model_half_connector,
                model_line,
                model_short,
                ])

    # That's all folks
    return model # 1-port scikit-rf network object

@loop_for_uncertainty_propagation
def standard_offset_short_F(
        freq = rf.Frequency(1, 50, 50, 'GHz'), # typical frequency list
        F_do = 2.4E-3, # meters, female connector outer conductor diameter
        F_di = 1.0423E-3, # meters, female inner conductor diameter
        F_fo = 15E-6, # meters, female outer chamfer length
        F_fi = 50E-6, # meters, female inner chamfer length
        F_dh = 530E-6, # meters, female inner bore diameter
        F_hl = 150E-6, # meters, female inner bore depth after inner chamfer
        F_rc = 0.000001, # ohm, female contact resistance
        F_pd = 511E-6, # meters, female pin diameter of male mating pin
        F_pg_ideal = 15E-6, # meters, female ideal pin gap
        F_pr = 20E-6, # meters, female pin recession (negative values indicate pin protrusion)
        F_zero_length=True, # female refrence plane location, if True then deembed the physical lenght of the connector with a length of ideal coax     
        L_do = 2.4E-3, # meters, transmission line outer conductor diameter
        L_di = 1.0423E-3, # meters, transmission line inner conductor diameter
        L_length = 20E-3, # meters, transmission line length
        ):
    
    # This is a model for a 2.4 mm offset short with a male half connector

    # Make the half connector model for port 1 of the air line
    model_half_connector = connector_half_female_slotless_v2(
        freq = rf.Frequency(1, 50, 50, 'GHz'), # typical frequency list
        do = F_do, # meters, female outer conductor diameter
        di = F_di, # meters, female inner conductor diameter
        fo = F_fo, # meters, female outer chamfer length
        fi = F_fi, # meters, female inner chamfer length
        dh = F_dh, # meters, inner bore diameter
        hl = F_hl, # meters, inner bore depth after inner chamfer
        rc = F_rc, # ohm, contact resistance
        pd = F_pd, # meters, pin diameter
        pg_ideal = F_pg_ideal, # meters, ideal pin gap
        pr = F_pr, # meters, pin recession (negative values indicate pin protrusion)
        orientation = 2, # Connector orientation. 1 means the ideal-coax side of the half connector is on port 1 and the "connector" is on port 2. Orientation 2 is the other way.
        zero_length = F_zero_length, # If True, then deembed the physical length of the connector with a length of ideal coax
        )
    
    # Make a model for an ideal air line (lossless and exactly 50 ohm)
    medium = Coaxial(
            freq = freq, # Frequency list
            z0_port=50, 
            Dint=L_di, # meters, inner conductor diameter
            Dout=L_do, # meters, outer conductor diameter
            epsilon_r=1, 
            tan_delta=0, 
            sigma=1e+99)
    model_line = medium.line(L_length, unit='m')
    
    # Make a model for an ideal short
    model_short = rf.Circuit.Ground(freq, name='short')
    
    # Cascade the models
    model = rf.cascade_list([
                model_half_connector,
                model_line,
                model_short,
                ])

    # That's all folks
    return model # 1-port scikit-rf network object





threefive= connector_full_female_slotless_with_cap_v2(
        freq = rf.Frequency(1, 33, 50, 'GHz'), # Typical frequency list
        do = 3.5E-3, # meters, outer conductor diameter
        di = 1.52E-3, # meters, inner conductor diameter
        fo = 15E-6, # meters, female outer chamfer length
        fi = 50E-6, # meters, female inner chamfer length
        dh = 950E-6, # meters, female inner bore diameter
        hl = 150E-6, # meters, female inner bore depth after inner chamfer
        rc = 0.000001, # ohm, contact resistance
        pd = 930E-6, # meters, pin diameter
        mo = 15E-6, # meters, male outer chamfer length
        mi = 15E-6, # meters, male inner chamfer length
        pg = 15E-6, # meters, pin gap
        orientation = 1, # Connector orientation
        zero_length = False, # If True, then deembed the physical lenght of the connector to the middle of the pin gap
        )

