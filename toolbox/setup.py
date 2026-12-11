from numpy import arange, meshgrid, zeros
import numpy as np
from numpy.fft import fftshift, ifft2
import cupy as cp

from fibremodes.analytical.LG.ModesGen import LGmodes
from fibremodes.analytical.HG.fibremodes import makeHGModes

from fibremodes.solvers import DoubleClad, GradedIndex, StepIndex, RadialModeSolver, ScalarModeSolver

SUPPORTED_MODES_BASIS = ['LG', 'HG', 'custom']
SUPPORTED_MODES_SOLUTION = ['analytical', 'numerical']
SUPPORTED_MODES_BASIS_SOLVERS = ['radial', 'scalar']
SUPPORTED_FIBERS_TYPES = (DoubleClad, GradedIndex, StepIndex)
COVERGENCE_METRIC = ['overlap', 'crosstalk']

#TODO: Add custom mode basis support, in this scenario the user needs to handle the mode class
class optical_setup:
    """Optical System Configuration Class.

    Holds wavelength, focal lengths, SLM pixel specs, and SMF illumination
    inputs. Passed into slm_plane, k_space_plane, and illumination. Fibre
    parameters live on mode_basis_setup.
    
    Input arguments:

    wavelength (float): wavelength in um
    fin (float): focal length of the input lens in mm (single mode fibre collimation beam into the SLM)
    fout (float): focal length of the output lens in mm (output: injection to the MMF)
    masksize (int): size of the mask in pixels
    slm_pixel_size (float): size of the SLM pixel in um
    smf_in_NA (float): numerical aperture of the SMF input (used for SLM illumination calculation)
    smf_in_diameter (float): diameter of the SMF input in um (used for SLM illumination calculation)
    W0_slm (narray or None): Custom beam waist in (um). If illumination profile is provided, it will be used instead of the smf specs provided.
    pupil_um (float): pupil diameter in um before slm plane
    include_pupil (bool): hard-crop the illumination at the pupil disk
    """

    def __init__(self, wavelength, fin, fout, masksize, slm_pixel_size,
                smf_in_NA=0.1, smf_in_diameter=9, W0_slm=None,
                pupil_um = 7.5e3, include_pupil = False, **_ignored):
        self.wavelength = wavelength
        self.fin = fin
        self.fout = fout
        self.masksize = masksize
        self.slm_pixel_size = slm_pixel_size
        #This is use for the illumination beam definition
        self.smf_in_NA = smf_in_NA
        self.smf_in_diameter = smf_in_diameter
        self.W0_slm = W0_slm
        self.pupil_um = pupil_um
        self.include_pupil = include_pupil

class mode_basis_setup:
    """ Mode Basis Setup Class.
    method: str, supported: 'analytical', 'numerical'
    if analytical:
        type: str, supported: 'LG', 'HG', 'custom'
    if numerical:
        solver: str, supported: 'radial', 'scalar'
        fiber: DoubleClad | GradedIndex | StepIndex --> User need to import from rom fibremodes.solvers import DoubleClad, GradedIndex, StepIndex
        and pass the profile object.

    """
    def __init__(self, method: str, **kwargs):
        self.method = method
        if method not in SUPPORTED_MODES_SOLUTION:
            raise ValueError(f"Unsupported mode basis solution method: {method}")
        if method == 'analytical':
            type = kwargs.get('basis_type') #user needs to provide type
            if type is None:
                raise ValueError('Type is required for analytical mode basis')
            self.settings: _mode_basis_analytical = _mode_basis_analytical(type, **kwargs)
        elif method == 'numerical':
            solver = kwargs.get('solver')
            if solver is None:
                raise ValueError('Solver is required for numerical mode basis')
            fiber = kwargs.get('fiber')
            if fiber is None:
                raise ValueError(f'Fiber is required for numerical mode basis: Call the constructor for supported fiber : {SUPPORTED_FIBERS_TYPES}')
            self.settings: _mode_basis_numerical = _mode_basis_numerical(solver, fiber)

class _mode_basis_analytical:
    def __init__(self, type: str, **kwargs):
        """User need to provide MMF_mfd, MMF_mode_groups, MMF_diameter to 
        generate the mode basis.
        """
        self.type = type
        if type not in SUPPORTED_MODES_BASIS:
            raise ValueError(f"Unsupported mode basis type: {type}")
        # For analytical solution user need to have had provided
        self.MMF_mfd = kwargs.get('MMF_mfd')
        self.MMF_mode_groups = kwargs.get('MMF_mode_groups')
        self.MMF_diameter = kwargs.get('MMF_diameter')
        self.mode_basis = self.type

        if self.mode_basis == 'custom':
            if self.MMF_diameter is None:
                raise ValueError('MMF_diameter is required for custom mode basis')
            return 

        # No need for the rest if custom
        if self.MMF_mfd is None:
            raise ValueError('MMF_mfd is required for analytical mode basis')
        if self.MMF_mode_groups is None:
            raise ValueError('MMF_mode_groups is required for analytical mode basis')
        if self.MMF_diameter is None:
            raise ValueError('MMF_diameter is required for analytical mode basis')

class _mode_basis_numerical:
    def __init__(self, solver: str, fiber: DoubleClad | GradedIndex | StepIndex):
        self.solver = solver
        if solver not in SUPPORTED_MODES_BASIS_SOLVERS:
            raise ValueError(f"Unsupported mode basis solver: {solver}")
        self.fiber = fiber
        if not isinstance(fiber, SUPPORTED_FIBERS_TYPES):
            raise ValueError(f"Unsupported fiber type: {type(fiber)}")
        self.fiber_type = type(fiber).__name__

        #From the fibre profile the only necessary parameter is the core or most outter core so the GS can get the filtering window
        self.MMF_diameter = self.fiber.boundary_radii()[-1] * 2 * 1e6 #convert to um from meters
        self.mode_basis = None


class GS_mask_setup:
    """Scalar configuration for GS mask computation (no arrays).

    Controls SLM downsampling/upsampling and iteration limit. Passed into
    slm_plane and GS engines.
    """

    def __init__(self, num_masks = None, convergence_metric = 'overlap', goal_value = 0.99, 
                    convergence_check_interval = 1, 
                    min_core_coupling_SNR_dB = 20, # Ratio between coupled power and uncontrolled power in the core.
                    min_annulus_coupling_SNR_dB = 15, # Ratio between coupled power and power in the allowed disk.
                    downscale=1, upsample=0, MAX_iterations=300,  minium_efficiency=0.1,
                    filtering:bool = False,
                    filtering_factor=2, filtering_mask_radius_factor=4):
     
        self.num_masks = num_masks
        self.convergence_metric = convergence_metric
        if convergence_metric not in COVERGENCE_METRIC:
            raise ValueError(f"Unsupported convergence metric: {convergence_metric}")
        self.goal_value = goal_value
        self.convergence_check_interval = convergence_check_interval
        self.downscale = downscale
        self.upsample = upsample
        self.MAX_iterations = MAX_iterations
        self.minium_efficiency = minium_efficiency
        self.min_core_coupling_SNR_dB = min_core_coupling_SNR_dB
        self.min_annulus_coupling_SNR_dB = min_annulus_coupling_SNR_dB
        self.filtering = filtering
        self.filtering_factor = filtering_factor # Streght to supress high frequencies
        self.filtering_mask_radius_factor = filtering_mask_radius_factor # This is a safety guard in function of the fibre core radius

#! This classes take optical setup and masksetup as input, in theory user does not need to
#! deal with them and the parent classes will handle the setup and the computation.
class slm_plane:
    """SLM geometry at the mask plane (CPU numpy arrays).

    Computes the padded/downsampled SLM grid and polar radius R.
    Outputs: SLM_PLANE, R, SLM_PLANE_N, SLM_PLANE_L, SLM_N.
    Rebuild a new instance when downscale or upsample changes.
    """

    def __init__(self, opticalsetup: optical_setup, masksetup: GS_mask_setup, printting=True):
        pixelcount = opticalsetup.masksize
        pixel_size = opticalsetup.slm_pixel_size
        downscale = masksetup.downscale
        upsampling = masksetup.upsample
        self.SLM_PLANE, self.R, self.SLM_PLANE_N, self.SLM_PLANE_L, self.SLM_N = self.define_slm_plane(pixelcount, pixel_size, downscale, upsampling, printting)

    @staticmethod    
    def define_slm_plane (pixelcount, pixel_size, downscale, upsampling, printting = True):
        """
        IN:
            pixelcount (int): number of pixel (only working for square masks)
            pixel_size (float) : pixel size in um
            downscale (int) : factor to downscale the slm, it is like increase the pixel size keeping real total dimensions
            upsampling (_type_): In case we will be padding the SLM space to increase resolution at the Fourier space
        OUT:          
        """
        
        ext_samples = upsampling * pixelcount
        total_samples = (pixelcount + ext_samples) // downscale #Total number of sample slm + padding
        slm_samples = pixelcount // downscale #Total number of samples avaliable inside the slm area
        slm_size = (pixel_size * downscale) * slm_samples
        artif_pixel = (pixel_size * downscale)
        x_slm = arange(-slm_samples//2,slm_samples//2,1) * artif_pixel
        X_slm, Y_slm = meshgrid(x_slm,x_slm)
        R_SLM = np.sqrt(X_slm**2 + Y_slm**2)
        SLM_PLANE = zeros((total_samples,total_samples))
        total_length = total_samples * artif_pixel
        
        if printting == True:
            print("SLM size =",slm_size,'um')
            print("Artificial SLM size =",total_length,'um')
            fs = total_samples / total_length
            print("Spatial resolution",fs,'um-1')
            print('Image plane samples',total_samples,'x',total_samples)
            print('Useful SLM samples',slm_samples,'x',slm_samples)
            
        return SLM_PLANE, R_SLM, total_samples, total_length, slm_samples


class k_space_plane:
    """Fibre-face (Fourier) plane coordinates in k-space (CPU numpy arrays).

    Depends on slm_plane grid size and optical_setup.fout.
    Outputs: px_kspace, Xk, Yk. Rebuild when slm_plane changes.
    """

    def __init__(self, opticalsetup: optical_setup, slmplane: slm_plane, printting=True):
        wlength = opticalsetup.wavelength
        N = slmplane.SLM_PLANE_N
        L = slmplane.SLM_PLANE_L
        f = opticalsetup.fout
        self.px_kspace, self.Xk, self.Yk, self.max_spectral_distance_um = self.define_Kspace(wlength, N, L, f, printting)

    @staticmethod
    def define_Kspace(wlength, N, L, f, printting = True ):
        #K space - fiber faced
        k0 = 2 * np.pi / wlength
        samples = N# SLM number of pixels / downscale
        px_kspace = wlength * f / L #um
        x = np.arange(-samples//2,samples//2,1) * px_kspace
        Xk,Yk = np.meshgrid(x,x) 
        #Fourier Plane Data
        if printting == True:
            print('Pixel size FFT',px_kspace,'um')
            print('MAX spectral distance +-', px_kspace*samples//2, 'um') 
        
        return px_kspace, Xk, Yk,  px_kspace*samples//2


class illumination:
    """Gaussian illumination beam on the SLM plane (CPU numpy array).

    Embeds the normalized beam into SLM_PLANE geometry from slm_plane.
    Output: ILLUMINATION — upload to gpu_memory before the GS loop.
    """

    def __init__(self, opticalsetup: optical_setup, slmplane: slm_plane, printting=True):
        _wlength = opticalsetup.wavelength
        self._R = slmplane.R
        self._AREA = slmplane.SLM_PLANE
        f_in = opticalsetup.fin
        d_smf = opticalsetup.smf_in_diameter
        NA_smf = opticalsetup.smf_in_NA
        slm_W0 = opticalsetup.W0_slm
        self.include_pupil = opticalsetup.include_pupil
        self.pupil_radius = opticalsetup.pupil_um / 2
        self.mode = None
        self._calculated_W0 = None
        self._opticalsetup = opticalsetup #store a view of the opticalsetup object
        self.ILLUMINATION, self.mode, self._calculated_W0 = self.define_IlluminationBeam(_wlength, self._R, self._AREA,
         f_in, d_smf, NA_smf, slm_W0, self.include_pupil, self.pupil_radius, printting)
        

    @staticmethod
    def define_IlluminationBeam(wlength, R, AREA, f_in, d_smf, NA_smf, slm_W0 = None, apply_pupil = False, pupil_radius = None, printting = True):
        
        if slm_W0 != None:
            w0_slm = slm_W0
            mode = 'Custom Beam Waist'
        else:
            V_smf = (2*np.pi*NA_smf * d_smf/2) / wlength
            w0_smf = d_smf/2* (0.65 + (1.619/V_smf**1.5) + (2.879/V_smf**6))#2*wlength / (pi*NA_smf)
            zr = np.pi * w0_smf**2 / wlength
            w0_slm = w0_smf * np.sqrt(1 + (f_in/zr)**2)
            mode = 'Single Mode Fiber'
            
        slm_ill = np.exp(-(R/w0_slm)**2) #exp(-(R/w0_slm)**2)

        if apply_pupil == True:
            if pupil_radius <= 0:
                raise ValueError('Pupil radius must be greater than 0')
            slm_ill[R > pupil_radius] = 0

        slm_ill = slm_ill / np.sqrt(np.sum(np.abs(slm_ill)**2)) #Normalize the illumination beam
        c = AREA.shape[0]//2
        #slm_c = num_px_slm //2
        dd = slm_ill.shape[0]//2
        #Zero padding if upsample is not zero
        AREA[c-dd:c+dd,c-dd:c+dd] = slm_ill
        INPUT_BEAM = AREA
        
        if printting == True:
            print('Beam waist in the SLM -->', w0_slm *1e-3,' mm , Calculated via: ', mode, ' Pupil included:', apply_pupil)

        return INPUT_BEAM, mode, w0_slm

    def update(self, smf_in_NA=None, smf_in_diameter=None, W0_slm=None, printting=True):
        if smf_in_NA is not None:
            self._opticalsetup.smf_in_NA = smf_in_NA
        if smf_in_diameter is not None:
            self._opticalsetup.smf_in_diameter = smf_in_diameter
        if W0_slm is not None:
            self._opticalsetup.W0_slm = W0_slm

        self.ILLUMINATION, self.mode, self._calculated_W0 = self.define_IlluminationBeam(self.opticalsetup.wavelength, self._R, self._AREA, 
        self._opticalsetup.fin, self._opticalsetup.smf_in_diameter, 
        self._opticalsetup.smf_in_NA, self._opticalsetup.W0_slm, self.include_pupil, self.pupil_radius, printting=printting)


class modes:
    """GS engine works on mode basis. This class is used to interface the mode bases.
    This inclide generation of them. Currently, LG and HG modes. User can provide manually a custom mode basis.
    For instance when the mode basis comes from a non-analytical solution.
    """

    def __init__(self, mmfSetup: mode_basis_setup, slmplane: slm_plane, kspaceplane: k_space_plane):
        basis = mmfSetup.settings.mode_basis
        method = mmfSetup.method

        self._basis = basis
        self._modes_SLM = None

        self.index= None
        self.piramid_scheme = None #This means that the mode index matches the piramid index (so it is complete)
        self.modes_array_all = None
        self.modes_array = None
        self.total_modes_in_the_basis =  None

        #Generate basis if analytical
        if method == 'analytical':
            if basis == 'LG':
                LGmodesObject = LGmodes(mmfSetup.settings.MMF_mfd, mmfSetup.settings.MMF_mode_groups, slmplane.SLM_PLANE_N, kspaceplane.px_kspace, 
                generateModes = True, wholeSet = True, engine='GPU', multicore=True) #object]
                self.index= LGmodesObject.index
                self.piramid_scheme = self._calculate_piramid_indexing(self.index)
                self.modes_array_all = LGmodesObject.LGmodesArray__ # Full modes piramid
                self.modes_array = LGmodesObject.LGmodesArray  # Half modes piramid
                self.total_modes_in_the_basis =  mmfSetup.settings.MMF_mode_groups*( mmfSetup.settings.MMF_mode_groups+1)//2

                #delete the mode object to free gpu memory
                del LGmodesObject
                cp.get_default_memory_pool().free_all_blocks()

            elif basis == 'HG':
                #makeHGmodes expect the beam waist in pixels, not in um
                w0_px = (mmfSetup.settings.MMF_mfd / 2) / kspaceplane.px_kspace
                HGmodes = makeHGModes(slmplane.SLM_PLANE_N, w0_px, mmfSetup.settings.MMF_mode_groups)
                self.modes_array_all = HGmodes
                self.total_modes_in_the_basis =  mmfSetup.settings.MMF_mode_groups*( mmfSetup.settings.MMF_mode_groups+1)//2

            elif basis == 'custom':

                print('Custom mode basis selected, the user needs to handle the mode class. Use the set_mode_basis method to set the mode basis.')

            else:
                raise ValueError(f"Unsupported mode basis: {basis}")
        #!Here we will solve waveequation with autosampling so it used minimum samples, then we will resample the modes to the fibreplane
        elif method == 'numerical':
            print('Numerical mode basis selected')
            solver = mmfSetup.settings.solver
            N = slmplane.SLM_PLANE_N
            wav = mmfSetup.settings.fiber.wavelength
            #! Radial works in 1D, then resample to 2D
            print(f'solver: {solver}')
            if solver == 'radial':
                r, nr = mmfSetup.settings.fiber.index_1d()
                solver = RadialModeSolver(r, nr, wavelength = wav)
                solver.calculate_modes() #this run the solver
                #now resample to a 2D grid using the real physical properties
                _ = solver.calculate_2d_modes(N = N, pixel_pitch = kspaceplane.px_kspace * 1e-6) 
                self.modes_array_all = solver.modes_2D() #returns the array
            #! Scalar works in 2D, we resample to the physical properties
            elif solver == 'scalar':
                x, n = mmfSetup.settings.fiber.index_2d()
                modes_mode_estimate = mmfSetup.settings.fiber.estimate_num_modes(wav_nm = wav * 1e9) #it needs it in nm 
                solver = ScalarModeSolver(x, n, wavelength=wav, n_modes=modes_mode_estimate)
                solver.calculate_modes() #this run the solver
                
                self.modes_array_all = solver.resample_modes(N = N, pixel_pitch = kspaceplane.px_kspace * 1e-6)

            # The solvers do not scale the fields. Match LG/HG: each mode has discrete power 1.
            self.modes_array_all = self._unitary_power(self.modes_array_all)
            self.total_modes_in_the_basis = self.modes_array_all.shape[0]

    def modes_at_SLM_plane(self):
        self.modes_SLM = fftshift(ifft2(fftshift(self.modes_array_all, axes = (1,2)), axes = (1,2)), axes = (1,2))

    @staticmethod
    def _unitary_power(modes):
        """Scale each mode so the sum of ``|field|²`` over the fibre grid is 1."""
        modes = np.asarray(modes)
        power = np.sum(np.abs(modes) ** 2, axis=(-2, -1), keepdims=True)
        scale = np.sqrt(np.where(power > 0, power, 1.0))
        return modes / scale

    def set_mode_basis(self, modes):
        self.modes_array_all = modes
        self.total_modes_in_the_basis = self.modes_array_all.shape[0]

    @staticmethod
    def _calculate_piramid_indexing(index_mode):
        piramid = {}
        cnt = 0
        for idx, (n,m) in enumerate(zip(index_mode[0,:],index_mode[1, :])):
            if m != 0:
                piramid[idx] = [cnt, cnt+1]
                cnt += 2
            else:
                piramid[idx] = [cnt]
                cnt += 1

        return piramid


class filters:
    """Spatial core mask and Gaussian scatter filter (CPU numpy arrays).

    Depends on slm_plane, k_space_plane, and optical_setup.MMF_diameter.
    Outputs: R0 (core mask), gaussianFilter — upload both to gpu_memory for GS.
    Rebuild a new instance when k-space grid or fibre/filter params change.
    """

    def __init__(self, slmplane: slm_plane, mmfSettings: mode_basis_setup, kspaceplane: k_space_plane,
                 filtering_mask_radius_factor=4, filtering_factor=2):
        samples = slmplane.SLM_PLANE_N
        RR = np.sqrt(kspaceplane.Xk**2 + kspaceplane.Yk**2)
        R0 = zeros((samples,samples))
        self.R0 = zeros((samples,samples))
        self.R_core = np.zeros_like(R0)
        d_mmf = mmfSettings.settings.MMF_diameter
        r_filter = filtering_mask_radius_factor * d_mmf/2
        r_core = d_mmf/2
        print('Forbiden area r <',r_filter,'um')
        self.R0[RR < r_filter] = 1  
        self.R_core[RR < r_core] = 1     

        self.kspaceplane = kspaceplane
        self.gaussianFilter = self._calGaussianFilter(self.kspaceplane.Xk, RR, R0, r_filter, filtering_factor)   

    @staticmethod
    def _calGaussianFilter(X, RR, R0, crop, selectivity):
        fil_mod = zeros(R0.shape)

        fil_selectivity = selectivity
        wfil = X.shape[0] // fil_selectivity
        fil = np.exp(-((RR-crop ) /wfil)**2)
        fil_mod = (fil*(np.negative(R0)+1))
        fil_mod = fil_mod / fil_mod.max()
        
        return(fil_mod)


#! Containers of arrays where operations are performed.
class cpu_memory:
    """Lightweight CPU array catalog. Stores references by name (no copy).

    Register arrays from domain objects after build/rebuild, then upload to gpu_memory.
    Typical names: ILLUMINATION, R0, gaussianFilter, LGmodes, Modes1D_bases, Modes1D_bases_conj.
    LGmodes (M, N, N) stays on CPU; per-mask slices are uploaded ad hoc by the engine.
    """

    def __init__(self):
        self._arrays = {}

    def register(self, name, arr):
        self._arrays[name] = arr
        setattr(self, name, arr)

    def get(self, name):
        return self._arrays[name]

    def clear(self, *names):
        for name in names:
            self._arrays.pop(name, None)
            if hasattr(self, name):
                delattr(self, name)

    def clear_all(self):
        for name in list(self._arrays):
            if hasattr(self, name):
                delattr(self, name)
        self._arrays.clear()

    def names(self):
        return list(self._arrays)

    def __contains__(self, name):
        return name in self._arrays


class gpu_memory:
    """GPU array registry for GS engines. Device copies and GPU-native buffers.

    Setup arrays (upload from cpu_memory or replace from domain objects):
      ILLUMINATION, R0, gaussianFilter, Modes1D_bases, Modes1D_bases_conj
    Runtime buffers (allocate): phase_masks, fidelity, efficiency, worker scratch

    Sync workflow:
      1. Build/rebuild domain objects
      2. cpu.register(...) for each CPU array
      3. gpu.upload(cpu, ...) or gpu.replace(...) after partial rebuild
      4. On grid-size change: gpu.clear_all() then full re-upload
    """

    def __init__(self):
        self._arrays = {}

    def register(self, name, gpu_array):
        self.clear(name)
        self._arrays[name] = gpu_array
        setattr(self, name, gpu_array)

    def replace(self, name, cpu_array, dtype=None):
        self.clear(name)
        gpu_array = cp.asarray(cpu_array)
        if dtype is not None:
            gpu_array = gpu_array.astype(dtype)
        self._arrays[name] = gpu_array
        setattr(self, name, gpu_array)

    def upload(self, cpu, *names, dtype=None):
        for name in names:
            if dtype is not None:
                dtype = cpu.get(name).dtype
            else:
                dtype = None
            self.replace(name, cpu.get(name), dtype=dtype)

    def allocate(self, name, shape, dtype=cp.complex64):
        self.clear(name)
        gpu_array = cp.zeros(shape, dtype=dtype)
        self._arrays[name] = gpu_array
        setattr(self, name, gpu_array)

    def get(self, name):
        return self._arrays[name]

    def clear(self, *names):
        for name in names:
            self._arrays.pop(name, None)
            if hasattr(self, name):
                delattr(self, name)

    def clear_all(self):
        for name in list(self._arrays):
            if hasattr(self, name):
                delattr(self, name)
        self._arrays.clear()

    def free_pool(self):
        cp.get_default_memory_pool().free_all_blocks()
