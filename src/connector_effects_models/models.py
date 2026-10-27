"""
Created on Fri Aug 30 09:47:33 2024

@authors: cjl2 and crc9
"""



import numpy as np
import scipy.integrate as integrate
import skrf as rf # scikit-rf
from skrf.media import Coaxial, DistributedCircuit
from scipy.special import hankel1, hankel2, h1vp, h2vp
import connector_effects_models.dataformats as dfm
import xarray as xr






def radial_slot_analytic(
        freq: rf.frequency.Frequency = rf.Frequency(1, 50, 50, 'GHz'),
        di: float = 1.0423E-3,   # meters, inner conductor outer diameter (port 1 at r = di/2)
        pd: float = 511E-6,      # meters, pin diameter (port 2 at r = pd/2)
        pg: float = 20E-6,       # meters, pin gap (= d in the LaTeX)
        z0_port: float = 50.0,   # ohm, reference impedance for S-parameters
        ):



    # Physical constants
    mu0  = 4 * np.pi * 1e-7         
    c0   = 299_792_458.0       
    eps0 = 1.0 / (mu0 * c0**2)  
    EpsR = 1.0  
    mu   = mu0
    eps  = EpsR * eps0

    d = pg      # axial gap height
    b = di / 2  # outer radius  – Port 1
    a = pd / 2  # inner radius  – Port 2

    f   = freq.f                   
    w   = 2 * np.pi * f    
    beta = w / c0      



    eta = np.sqrt(mu / eps) 

    def Z0(r):
        return eta * d / (2 * np.pi * r)

    # Hankel functions and their r-derivatives 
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
    ba = beta * a   
    bb = beta * b  

    H1a,  H2a  = H1(ba),  H2(ba)
    H1b,  H2b  = H1(bb),  H2(bb)
    dH1a, dH2a = dH1(ba), dH2(ba)
    dH1b, dH2b = dH1(bb), dH2(bb)

    Z0a = Z0(a)  
    Z0b = Z0(b)  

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

# Conjugate to convert e^{+iwt} -> e^{-iwt} 
    net = rf.Network(frequency=freq, z=np.conj(Z_mat), z0=z0_port)
    return net



def inductance_coax(a,b):
    
    # a is the inner radius of a coax in meters
    # b is the outer radius of a coax in meters
    # L is the inductance per unit length of the coax in Henries per meter
    
    # Fundamental constants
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
    
    
    coax_ideal =  Coaxial(frequency=freq, z0_port=50, Dint=diameter_inner_conductor, Dout=diameter_outer_conductor, epsilon_r=1, tan_delta=0, sigma=1e+99)
    coax_pin =    Coaxial(frequency=freq, z0_port=50, Dint=diameter_pin,             Dout=diameter_outer_conductor, epsilon_r=1, tan_delta=0, sigma=1e+99)
    coax_hybrid = DistributedCircuit(frequency=freq, z0_port=50, C=coax_ideal.C, L=coax_pin.L, R=0, G=0)
    pingap_pg = coax_hybrid.line(pin_gap, unit='m') # a length of coax
         
    # That's all folks
    return pingap_pg # 2-port scikit-rf network object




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
    
    # Build a model for the contact resistance
    contact_rc = coax_micro.resistor(contact_resistance) ** coax_micro.short()
    
    # Make a series element out of the inner chamfer, inner bore, and contact resistance
    oneport = taper_fi ** bore_hl ** contact_rc # The first two are two-port networks, but the last one is a one-port network, so the whole thing forms a one-port network
    inner_network = rf.Circuit.SeriesImpedance(freq, oneport.z[:,0,0], 'series_impedance', z0=50) # The shunt impedance of the one-port network is a series impedance in the connector
    
    # That's all folks
    return inner_network # 2-port scikit-rf network object



def male_inner_chamfer_v1(
        freq = rf.Frequency(1, 50, 50, 'GHz'), # typical frequency list
        diameter_outer_conductor = 2.4E-3, # meters, outer conductor diameter
        diameter_inner_conductor = 1.0423E-3, # meters, inner conductor diameter
        diameter_pin = 511E-6, # meters, pin diameter
        length_chamfer = 15E-6, # meters, male inner conductor chamfer length
        zero_length = True
        ):
    
    # This is a model of the chamfer at the base of the male pin. It connects the male pin to the face of the male center conductor.
    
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
    
    if zero_length:
        
        # Make a network that represents how the chamfer would behave if it was just a length of ideal-diameter pin
        line_segment = pin_gap_no_cap_v1(
            freq = freq, # typical frequency list
            diameter_outer_conductor = diameter_outer_conductor, # meters, outer conductor diameter
            diameter_inner_conductor = diameter_inner_conductor, # meters, inner conductor diameter
            diameter_pin = diameter_pin, # meters, pin diameter
            pin_gap = length_chamfer, # meters, distance between center conductor pin faces
            )
        
        
        # De-embed the ideal pin from the tapered pin
        taper_mi = taper_mi ** line_segment.inv # de-embed the length of line from port 2 by right-multiplying with the inverse
        
    
    # That's all folks
    return taper_mi  # 2-port scikit-rf network object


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
    
    outer_chamfer = inner_conductor_outer_chamfer_v1(
        freq = freq, # frequency list
        diameter_outer_conductor = do, # meters, outer conductor diameter
        diameter_inner_conductor = di, # meters, inner conductor diameter
        length_chamfer = mo, # meters, inner conductor chamfer length
        zero_length = False,
        )
    
    # Build a model for the male inner chamfer
    inner_chamfer = male_inner_chamfer_v1(
        freq = freq, # frequency list
        diameter_outer_conductor = do, # meters, outer conductor diameter
        diameter_inner_conductor = di, # meters, inner conductor diameter
        diameter_pin = pd, # meters, pin diameter
        length_chamfer = mi, # meters, male inner conductor chamfer length
        zero_length = False, # We are going to model the full length of the pin gap next, so we don't want the length of the taper here.
        )
    
    # Build a model for the pin gap
    pingap_pg = pin_gap_no_cap_v1(
        freq = freq, # frequency list
        diameter_outer_conductor = do, # meters, outer conductor diameter
        diameter_inner_conductor = di, # meters, inner conductor diameter
        diameter_pin = pd, # meters, pin diameter
        pin_gap=pr-mi, # meters, difference between specified pin recession and the ideal pin gap
        )
    
    
    # Put the outer chamfer, inner chamfer, and pin gap in series
    half_connector = outer_chamfer ** inner_chamfer ** pingap_pg
    
    if zero_length:
        half_connector = translate_reference_planes(
            half_connector, # scikit-rf network object
            length_port1=mo+pr, # meters, distance to translate the reference plane on port 1, positive is away from network analyzer
            length_port2=0, # meters, distance to translate the reference plane on port 2, positive is away from network analyzer
            diameter_outer_conductor = do, # meters, outer conductor diameter
            diameter_inner_conductor = di, # meters, inner conductor diameter
            )
        
    # Flip the ports if needed
    if orientation == 2:
        half_connector = half_connector.flipped()
    
    
    # That's all folks
    return half_connector # 2-port scikit-rf network object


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
    
    # Transition inductance (1d) between the radial slot and the bore stays lumped
    # (screened region, no capacitance assigned).
    coax_pinbore = Coaxial(frequency=freq, z0_port=50, Dint=pd, Dout=dh,
                       epsilon_r=1, tan_delta=0, sigma=1e+99)

    model_corner = DistributedCircuit(
        frequency=freq, z0_port=50,
        C=coax_pinbore.C*1e-6,   # C approx 0 keeps the line well-conditioned
        L=coax_pinbore.L, R=0, G=0,
    ).line(pg_ideal, unit='m')
    
    taper_fi = rf.taper.Linear(
        med=Coaxial,
        param='Dout',
        start=dh+2*fi,
        stop=dh,
        length=fi,
        n_sections=max(int(np.ceil(fi/1E-6)),1),  # one segment per micron, min one
        med_kw={'frequency': freq,
                'z0_port': 50,
                'Dint': pd,
                'epsilon_r': 1,
                'tan_delta': 0,
                'sigma': 1e+99}
        ).network
    
    coax_micro = Coaxial( # This coax is inside the female collet.
        frequency=freq, 
        z0_port=50, 
        Dint=pd, 
        Dout=dh, 
        epsilon_r=1, 
        tan_delta=0, 
        sigma=1e+99) 
    model_hl = coax_micro.line(hl, unit='m')
    
    # Build a model for the contact resistance
    model_rc = coax_micro.resistor(rc) ** coax_micro.short()
    
    # Cascade: slot -> transition inductance (1d) -> inner chamfer taper (1e) -> bore (1f) -> contact (1g)
    model_cascaded = model_slot ** model_corner ** taper_fi ** model_hl ** model_rc
    
    # Convert the one-port into a series impedance
    Z = rf.Circuit.SeriesImpedance(freq, model_cascaded.z[:,0,0], 'series_impedance', z0=50) # The shunt impedance of the one-port network is a series impedance in the connector
    
    # Extract the effective resistance and inductance
    R_eff = (-1/Z.y[:,0,1]).real
    L_eff = ((-1/Z.y[:,0,1])/(1j*freq.w)).real
    
    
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
  
    # Make a second pin-gap model to tune up the length of the pin gap
    model_tune_up_pin_gap = pin_gap_no_cap_v1(
        freq = freq, # Frequency list
        diameter_outer_conductor = do, # meters, outer conductor diameter
        diameter_inner_conductor = di, # meters, inner conductor diameter
        diameter_pin = pd, # meters, pin diameter
        pin_gap=pr-pg_ideal, # meters, difference between specified pin recession and the ideal pin gap
        )
    
    # Put the chamfer, the pin gap with capacitance
    half_connector = model_chamfer_female ** model_pg_ideal_eff ** model_tune_up_pin_gap
    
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