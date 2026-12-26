import os
import numpy as np
# from numpy.core.shape_base import block
import pyopencl as cl
from pyopencl.tools import get_test_platforms_and_devices
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter

import PyFWI.fwi_tools as tools
from PyFWI.fwi_tools import expand_model
import PyFWI.acquisition as acq
from PyFWI.processing import prepare_residual
from PyFWI.grad_switcher import grad_lmd_to_vd


class WavePreparation:

    def __init__(self, inpa, src, 
                 rec_loc, model_shape, components=0, 
                 n_well_rec=0, chpr=10):
        '''
        A class to prepare the variable and basic functions for wave propagation.

        '''
        #TODO: work on how ypu specify the acq_type, getting n_well_rec, using that again fpr two .cl files
        keys = [*inpa]

        self.dt_scale = np.ceil(inpa['dt']/0.0006)
        self.t = inpa['t']
        self.dt_ext = inpa['dt']
        self.dt = inpa['dt'] / self.dt_scale
        self.fn = 1.0/2.0/0.0006

        self.nt = int(1 + self.t // self.dt)
        self.nt_ext = int(1 + self.t // self.dt_ext)

        self.nx = np.int32(model_shape[1])
        self.nz = np.int32(model_shape[0])

        if 'seimogram_shape' in keys:
            self.seismo_shape  = inpa['seimogram_shape']
        else: # if is not defined, make seismogram as [nt, nr * ns]
            self.seismo_shape = '2d'
            
        if 'g_smooth' in keys:
            self.g_smooth = inpa['g_smooth']
        else:
            self.g_smooth = 0

        if 'npml' in keys:
            self.npml = inpa['npml']
            pmlR = inpa['pmlR']
            pml_dir = inpa['pml_dir']
        else:
            self.npml = 0
            pmlR = 0
            pml_dir = 2
            
        if 'sdo' in keys:
            self.sdo = np.int32(inpa['sdo'] / 2)
        else:
            self.sdo = 2

        if 'rec_dis' in keys:
            rec_dis = inpa['rec_dis']
        else:
            rec_dis = (rec_loc[1,:] - rec_loc[0,:]).max()
        
        if 'acq_type' in keys:
            self.acq_type = inpa['acq_type']
        else:
            self.acq_type = 1
            
        if 'energy_balancing' in keys:
            self.energy_balancing = inpa['energy_balancing']
        else:
            self.energy_balancing = False
            
            
        # Number of samples in x- and z- direction by considering pml
        self.tnx = np.int32(self.nx + 2 * self.npml)
        self.tnz = np.int32(self.nz + 2 * self.npml)

        self.dh = np.float32(inpa['dh'])

        self.srcx = np.int32(src.i + self.npml)
        self.srcz = np.int32(src.j + self.npml)
        src_loc = np.vstack((self.srcx, self.srcz)).T

        self.src = src
        self.ns = np.int32(src.i.size)
        
        self.dxr = np.int32(rec_dis / self.dh)

        chp = int(chpr * self.nt / 100)
        self.chp = np.linspace(0, self.nt-1, chp, dtype=np.int32)
        if (len(self.chp) < 2): #& (chpr != 0)
            self.chp = np.array([1, self.nt-1])

        self.nchp = len(self.chp)
        # Take chpr into account

        self.rec_loc = rec_loc
        self.nr = rec_loc.shape[0]
        self.n_well_rec = n_well_rec
        self.n_surface_rec = self.nr - 2 * n_well_rec

        if n_well_rec ==0 and self.acq_type == 2:
            raise Exception(" Number of geophons in the wells is not defined")

        # The matrix containg the geometry of acquisittion (Never used really)
        data_guide = acq.acquisition_plan(self.ns, self.nr, src_loc, self.rec_loc, self.acq_type, n_well_rec, self.dh)

        self.data_guide_sampling = acq.discretized_acquisition_plan(data_guide, self.dh, self.npml)

        self.rec_top_left_const = np.int32(0)
        self.rec_top_left_var = np.int32(0)
        self.rec_top_right_const = np.int32(0)
        self.rec_top_right_var = np.int32(0)
        self.rec_surface_const = np.int32(0)
        self.rec_surface_var = np.int32(0)

        if self.acq_type == 0:
            self.rec_top_right_const = np.int32(rec_loc[0, 0] / self.dh + self.npml)
            self.rec_top_right_var = np.int32(rec_loc[0, 1] / self.dh + self.npml)
            self.src_cts = src.i[0]

        elif self.acq_type == 1:
            self.rec_surface_const = np.int32(rec_loc[0, 1] / self.dh + self.npml)
            self.rec_surface_var = np.int32(rec_loc[0, 0] / self.dh + self.npml)
            self.src_cts = src.j[0]

        elif self.acq_type == 2:
            a = np.int32(rec_loc[-self.n_well_rec, :]/ self.dh + self.npml)
            self.rec_top_right_const = np.copy(a[0])
            self.rec_top_right_var = np.copy(a[1])

            a = np.int32(rec_loc[self.n_well_rec, :]/ self.dh + self.npml)
            self.rec_surface_const = np.copy(a[1])
            self.rec_surface_var = np.copy(a[0])

            self.rec_top_left_const = np.int32(rec_loc[0, 0] / self.dh + self.npml)
            self.rec_top_left_var = np.int32(rec_loc[:, 1] / self.dh + self.npml)[0]
            self.src_cts = src.j[0]

        # ======== Parameters Boundary condition ======
        self.dx_pml, self.dz_pml = tools.pml_counstruction(self.tnz, self.tnx, self.dh, self.npml,
                                                     pmlR, pml_dir)

        # Wavefield checkpoints stay on the device; per-checkpoint host copies
        # were blocking the queue on every tenth time step.
        self.W_b = {}

        self.D = tools.Fdm(order=self.sdo * 2)

        self.components = components

        # To call openCl
        # Select the platform (if not provided, pick 0)
        if "platform" in keys:
            platform = inpa["platform"]
        else:
            platform = 0

        # Choose th device (pick 0 if not provided)
        devices = get_test_platforms_and_devices()[0][1] # (platforms, devices)
        if "device" in keys:
            device = inpa["device"]
            if device >= len(devices):
                raise Exception("Bad chosen device. There are {} available device(s).".format(len(devices)))
            os.environ['PYOPENCL_CTX'] = str(platform) + ':' + str(device)
            os.environ['PYOPENCL_COMPILER_OUTPUT'] = '1'
        
        self.ctx = cl.create_some_context()
        self.queue = cl.CommandQueue(self.ctx)
        
        kernel, kernel_crosswell, kernel_surface = self.kernel_caller()

        self.prg_cw = cl.Program(self.ctx, kernel_crosswell).build()
        self.prg = cl.Program(self.ctx, kernel).build()
        self.prg_surf = cl.Program(self.ctx, kernel_surface).build()

        if self.acq_type == 0:
            self.prg.injSrc = self.prg_cw.injSrc
            self.prg.Adj_injSrc = self.prg_cw.Adj_injSrc
        elif self.acq_type == 1:
            self.prg.injSrc = self.prg_surf.injSrc
            self.prg.Adj_injSrc = self.prg_surf.Adj_injSrc

        for name in ("MakeAllZero", "MakeGradZero", "update_velx", "update_velz",
                     "update_tauz", "update_tauxz", "update_vel", "update_tau",
                     "Adj_update_tau", "Adj_update_v", "Grad",
                     "DampAtau", "Adj_update_v_x", "Adj_update_tau_x", "AddStressSrc",
                     "Adj_injSrcLeft", "Adj_injSrcRight", "Adj_injSrcSurface", "GradAll"):
            setattr(self.prg, name, cl.Kernel(self.prg, name))
        if self.acq_type == 2:
            self.prg.injSrc = cl.Kernel(self.prg, "injSrc")
            self.prg.injSrcOnly = cl.Kernel(self.prg, "injSrcOnly")
            self.prg.Adj_injSrc = cl.Kernel(self.prg, "Adj_injSrc")

        self.mf = cl.mem_flags

        # Buffer for the whole shot residual: upload once per adjoint run
        # instead of copying five small slices at every time step.
        res = np.zeros((self.nt_ext, int(self.ns) * self.nr)).astype(np.float32, order='C')

        self.res_vx_b = cl.Buffer(self.ctx, self.mf.READ_WRITE |
                                  self.mf.COPY_HOST_PTR, hostbuf=res)
        self.res_vz_b = cl.Buffer(self.ctx, self.mf.READ_WRITE |
                                  self.mf.COPY_HOST_PTR, hostbuf=res)
        self.res_taux_b = cl.Buffer(self.ctx, self.mf.READ_WRITE |
                                    self.mf.COPY_HOST_PTR, hostbuf=res)
        self.res_tauz_b = cl.Buffer(self.ctx, self.mf.READ_WRITE |
                                    self.mf.COPY_HOST_PTR, hostbuf=res)
        self.res_tauxz_b = cl.Buffer(self.ctx, self.mf.READ_WRITE |
                                     self.mf.COPY_HOST_PTR, hostbuf=res)

        checkpoint_bytes = self.tnz * self.tnx * 4
        self.checkpoint_bytes = checkpoint_bytes
        for key in ("vx", "vz", "taux", "tauz", "tauxz"):
            self.W_b[key] = cl.Buffer(
                self.ctx, self.mf.READ_WRITE,
                int(self.ns) * self.nchp * checkpoint_bytes)
        self.srcx_b = cl.Buffer(self.ctx, self.mf.READ_ONLY | self.mf.COPY_HOST_PTR,
                                hostbuf=np.ascontiguousarray(self.srcx, dtype=np.int32))
        self.srcz_b = cl.Buffer(self.ctx, self.mf.READ_ONLY | self.mf.COPY_HOST_PTR,
                                hostbuf=np.ascontiguousarray(self.srcz, dtype=np.int32))


        v = np.zeros(int(self.ns) * self.tnz * self.tnx).astype(np.float32, order='C')

        # Buffer for forward modelling
        self.vx_b = cl.Buffer(self.ctx, self.mf.READ_WRITE |
                              self.mf.COPY_HOST_PTR, hostbuf=v)
        self.vz_b = cl.Buffer(self.ctx, self.mf.READ_WRITE |
                              self.mf.COPY_HOST_PTR, hostbuf=v)
        self.taux_b = cl.Buffer(self.ctx, self.mf.READ_WRITE |
                                self.mf.COPY_HOST_PTR, hostbuf=v)
        self.tauz_b = cl.Buffer(self.ctx, self.mf.READ_WRITE |
                                self.mf.COPY_HOST_PTR, hostbuf=v)
        self.tauxz_b = cl.Buffer(self.ctx, self.mf.READ_WRITE |
                                 self.mf.COPY_HOST_PTR, hostbuf=v)

        # Buffer for seismograms
        seismogram_id = np.zeros((self.nt_ext, int(self.ns) * self.nr)).astype(np.float32, order='C')

        self.seismogramid_vx_b = cl.Buffer(
            self.ctx, self.mf.READ_WRITE | self.mf.COPY_HOST_PTR, hostbuf=seismogram_id)
        self.seismogramid_vz_b = cl.Buffer(
            self.ctx, self.mf.READ_WRITE | self.mf.COPY_HOST_PTR, hostbuf=seismogram_id)
        self.seismogramid_taux_b = cl.Buffer(
            self.ctx, self.mf.READ_WRITE | self.mf.COPY_HOST_PTR, hostbuf=seismogram_id)
        self.seismogramid_tauz_b = cl.Buffer(
            self.ctx, self.mf.READ_WRITE | self.mf.COPY_HOST_PTR, hostbuf=seismogram_id)
        self.seismogramid_tauxz_b = cl.Buffer(
            self.ctx, self.mf.READ_WRITE | self.mf.COPY_HOST_PTR, hostbuf=seismogram_id)

        # Make a list for seismograms
        self.seismogram = {
            'vx': np.zeros((self.nt_ext, self.nr, self.ns)).astype(np.float32, order='C'),
            'vz': np.zeros((self.nt_ext, self.nr, self.ns)).astype(np.float32, order='C'),
            'taux': np.zeros((self.nt_ext, self.nr, self.ns)).astype(np.float32, order='C'),
            'tauz': np.zeros((self.nt_ext, self.nr, self.ns)).astype(np.float32, order='C'),
            'tauxz': np.zeros((self.nt_ext, self.nr, self.ns)).astype(np.float32, order='C'),
        }

    def adjoint_buffer_preparing(self):
        # Buffer for gradient
        g_mu = np.zeros((self.tnz, self.tnx)).astype(np.float32, order='C')
        self.Gmu_b = cl.Buffer(self.ctx, self.mf.READ_WRITE | self.mf.COPY_HOST_PTR, hostbuf=g_mu)

        g_lam = np.zeros((self.tnz, self.tnx)).astype(np.float32, order='C')
        self.Glam_b = cl.Buffer(self.ctx, self.mf.READ_WRITE | self.mf.COPY_HOST_PTR, hostbuf=g_lam)

        g_rho = np.zeros((self.tnz, self.tnx)).astype(np.float32, order='C')
        self.Grho_b = cl.Buffer(self.ctx, self.mf.READ_WRITE | self.mf.COPY_HOST_PTR, hostbuf=g_rho)

        g_mu_precond = np.zeros((self.tnz, self.tnx)).astype(np.float32, order='C')
        self.g_mu_precond_b = cl.Buffer(self.ctx, self.mf.READ_WRITE | self.mf.COPY_HOST_PTR, hostbuf=g_mu_precond)

        self.g_lam_precond_b = cl.Buffer(self.ctx, self.mf.READ_WRITE | self.mf.COPY_HOST_PTR, hostbuf=g_mu_precond)

        self.g_rho_precond_b = cl.Buffer(self.ctx, self.mf.READ_WRITE | self.mf.COPY_HOST_PTR, hostbuf=g_mu_precond)

        # Buffer for backward modelling (one slice per shot)
        v = np.zeros(int(self.ns) * self.tnz * self.tnx).astype(np.float32, order='C')
        self.avx_b = cl.Buffer(self.ctx, self.mf.READ_WRITE |
                              self.mf.COPY_HOST_PTR, hostbuf=v)
        self.avz_b = cl.Buffer(self.ctx, self.mf.READ_WRITE |
                              self.mf.COPY_HOST_PTR, hostbuf=v)
        self.ataux_b = cl.Buffer(self.ctx, self.mf.READ_WRITE |
                                self.mf.COPY_HOST_PTR, hostbuf=v)
        self.atauz_b = cl.Buffer(self.ctx, self.mf.READ_WRITE |
                                self.mf.COPY_HOST_PTR, hostbuf=v)
        self.atauxz_b = cl.Buffer(self.ctx, self.mf.READ_WRITE |
                                 self.mf.COPY_HOST_PTR, hostbuf=v)

    def gradient_reading(self):
        g_mu = np.zeros((self.tnz, self.tnx)).astype(np.float32, order='C')

        g_lam = np.zeros((self.tnz, self.tnx)).astype(np.float32, order='C')

        g_rho = np.zeros((self.tnz, self.tnx)).astype(np.float32, order='C')

        cl.enqueue_copy(self.queue, g_mu, self.Gmu_b)
        cl.enqueue_copy(self.queue, g_lam, self.Glam_b)
        cl.enqueue_copy(self.queue, g_rho, self.Grho_b)

        if self.energy_balancing:
            g_mu_precond = np.zeros((self.tnz, self.tnx)).astype(np.float32, order='C')
            g_lam_precond = np.zeros((self.tnz, self.tnx)).astype(np.float32, order='C')
            g_rho_precond = np.zeros((self.tnz, self.tnx)).astype(np.float32, order='C')

            cl.enqueue_copy(self.queue, g_mu_precond, self.g_mu_precond_b)
            cl.enqueue_copy(self.queue, g_lam_precond, self.g_lam_precond_b)
            cl.enqueue_copy(self.queue, g_rho_precond, self.g_rho_precond_b)
        else:
            g_mu_precond = np.ones((self.tnz, self.tnx)).astype(np.float32, order='C')
            g_lam_precond = np.ones((self.tnz, self.tnx)).astype(np.float32, order='C')
            g_rho_precond = np.ones((self.tnz, self.tnx)).astype(np.float32, order='C')

        def denom2factor(precond0):
            precond = np.copy(precond0)

            factor = np.zeros((self.nz, self.nx), np.float32)

            denom = np.sqrt(precond)
            if self.acq_type == 0:
                denom = denom[self.npml + sdo:self.tnz - self.npml - sdo, self.npml + sdo + self.src_cts + 2:self.tnx - self.npml - sdo]
                factor[sdo:-sdo, sdo + self.src_cts + 2:-sdo] = 1 / denom
            else:
                denom = denom[self.npml + sdo + self.src_cts + 2:self.tnz - self.npml - sdo, self.npml + sdo:self.tnx - self.npml - sdo]
                factor[sdo + self.src_cts + 2:-sdo, sdo:-sdo] = 1 / denom

            factor = factor / np.abs(factor).max()

            return np.copy(factor)

        sdo = self.sdo

        if self.energy_balancing:
            factor_rho = denom2factor(g_rho_precond)
            factor_mu = denom2factor(g_mu_precond)
            factor_lam = denom2factor(g_lam_precond)
        else:
            factor_rho = factor_mu = factor_lam = np.ones((self.nz, self.nx), np.float32)
        def fold_halo(g):
            if g.shape[:2] != (self.tnz, self.tnx):
                return g
            iz = np.clip(np.arange(self.tnz, dtype=np.int32) - self.npml, 0, self.nz - 1)
            ix = np.clip(np.arange(self.tnx, dtype=np.int32) - self.npml, 0, self.nx - 1)
            flat = (iz[:, None] * self.nx + ix[None, :]).ravel()
            vals = g.astype(np.float64).ravel()
            out = np.bincount(flat, weights=vals, minlength=self.nz * self.nx).reshape(self.nz, self.nx)
            return out.astype(np.float32)
        grho = fold_halo(g_rho) * factor_rho
        gmu = fold_halo(g_mu) * factor_mu
        glam = fold_halo(g_lam) * factor_lam

        return glam, gmu, grho


    def make_seismogram(self, s=None, t=None):
        """Copy all shots' seismograms once and restore (time, receiver, shot) order."""
        def get_from_opencl(buffer):
            raw = np.zeros((self.nt_ext, int(self.ns), self.nr),
                           dtype=np.float32, order='C')
            cl.enqueue_copy(self.queue, raw, buffer)
            return np.transpose(raw, (0, 2, 1))

        for key in ("vx", "vz", "taux", "tauz", "tauxz"):
            self.seismogram[key][:, :, :] = get_from_opencl(
                getattr(self, f"seismogramid_{key}_b"))

    def make_residual(self, res, s, t):
        """
        This function reads the inject the residual to residual buffer based on source and the
        time step.

        Parameters
        ----------
            res: list
                list containing the residual of all parameters

            s : int
                Number of current acive source.

            t : float
                Current time step.
        """
        # Injection data into opencl
        res_src_vx = (res['vx'][np.int32(t - 1), s * self.nr:(s + 1) * self.nr]).astype(np.float32, order='C')
        cl.enqueue_copy(self.queue, self.res_vx_b, res_src_vx)

        res_src_vz = (res['vz'][np.int32(t - 1), s * self.nr:(s + 1) * self.nr]).astype(np.float32, order='C')
        cl.enqueue_copy(self.queue, self.res_vz_b, res_src_vz)

        res_src_taux = (res['taux'][np.int32(t - 1), s * self.nr:(s + 1) * self.nr]).astype(np.float32, order='C')
        cl.enqueue_copy(self.queue, self.res_taux_b, res_src_taux)

        res_src_tauz = (res['tauz'][np.int32(t - 1), s * self.nr:(s + 1) * self.nr]).astype(np.float32, order='C')
        cl.enqueue_copy(self.queue, self.res_tauz_b, res_src_tauz)

        res_src_tauxz = (res['tauxz'][np.int32(t - 1), s * self.nr:(s + 1) * self.nr]).astype(np.float32, order='C')
        cl.enqueue_copy(self.queue, self.res_tauxz_b, res_src_tauxz)

    def pml_preparation(self, v_max):

        vdx_pml = self.dx_pml * v_max
        vdz_pml = self.dz_pml * v_max
        self.vdx_pml_b = cl.Buffer(self.ctx, self.mf.READ_WRITE |
                                   self.mf.COPY_HOST_PTR, hostbuf=vdx_pml)
        self.vdz_pml_b = cl.Buffer(self.ctx, self.mf.READ_WRITE |
                                   self.mf.COPY_HOST_PTR, hostbuf=vdz_pml)

    def kernel_caller(self):
        '''
            This function is used to specify the constants for use in openCl's
            files and choose the asked openCl source to run based on the assumptions
            of problem.

            The coeeficients are based on Lavendar, 1988 and Hasym et al., 2014.

            Returns
            -------

                kernel_source : str
                    macro plus the openCl's source.
        '''
        if self.sdo == 2:  # For O4
            c1 = 9 / 8
            c2 = -1 / 24
            c3 = 0
            c4 = 0
        elif self.sdo == 4:  # For O8
            c1 = 1715 / 1434  #1.2257  #
            c2 = -114 / 1434  # - 0.099537  #
            c3 = 14 / 1434  # 0.018063  #
            c4 = -1 / 1434  # - 0.0026274  #

        macro = """
            #define Nz	   %d
            #define Nx     %d
            #define Ns     %d
            #define Nr     %d
            #define dt     %f
            #define dx     %f
            #define dz     %f
            #define npml   %d
            #define n_main_rec %d
            #define n_extera_rec %d

            #define sdo     %d
            #define c1     %f
            #define c2     %f
            #define c3     %f
            #define c4     %f

            #define center	   (i)*Nx + (j)

            #define below    (i+1)*Nx + (j)
            #define below2   (i+2)*Nx + (j)

            #define above     (i-1)*Nx + (j)
            #define above2    (i-2)*Nx + (j)

            #define right     (i)*Nx + (j+1)
            #define right2    (i)*Nx + (j+2)

            #define left    (i)*Nx + (j-1)
            #define left2   (i)*Nx + (j-2)

            // O4 kernels still contain c3/c4 terms. Use an in-bounds
            // address for those zero-weight loads at the grid boundary.
            #if sdo == 4
            #define wide_offset(n) n
            #else
            #define wide_offset(n) 0
            #endif
            #define below3 (i+wide_offset(3))*Nx + (j)
            #define below4 (i+wide_offset(4))*Nx + (j)
            #define above3 (i-wide_offset(3))*Nx + (j)
            #define above4 (i-wide_offset(4))*Nx + (j)
            #define left3 (i)*Nx + (j-wide_offset(3))
            #define left4 (i)*Nx + (j-wide_offset(4))
            #define right3 (i)*Nx + (j+wide_offset(3))
            #define right4 (i)*Nx + (j+wide_offset(4))

            #define ENERGY_BALANCING %d

            #define src_depth %d
            #define rec_top_left_const  %d
            #define rec_top_left_var %d
            #define rec_top_right_const %d
            #define rec_top_right_var %d
            #define rec_surface_const %d
            #define rec_surface_var %d


                //float Diff_Forward(float , float , float , float , int );
                //float Diff_Backward(float , float , float , float , int );
        """ % (self.tnz, self.tnx, self.ns, self.nr, self.dt, self.dh, self.dh, self.npml,
               self.n_surface_rec, self.n_well_rec, self.sdo,
               c1, c2, c3, c4, int(bool(self.energy_balancing)), self.src_cts,
               self.rec_top_left_const, self.rec_top_left_var,
               self.rec_top_right_const, self.rec_top_right_var,
               self.rec_surface_const, self.rec_surface_var)

        # Decide on openCl file based on medium type
        cl_file_name = "elastic.cl"

        # Call the openCl file
        path = os.path.dirname(__file__) + "/"
        f = open(path + cl_file_name, 'r')
        f_cw = open(path + 'elastic_crosswell.cl', 'r')
        f_surf = open(path + 'elastic_surface.cl', 'r')

        fstr = "".join(f.readlines())
        fstr_cw = "".join(f_cw.readlines())
        fstr_surf = "".join(f_surf.readlines())

        kernel_source = macro + fstr
        kernel_src_crosswell = macro + fstr_cw
        kernel_surface = macro + fstr_surf

        return kernel_source , kernel_src_crosswell, kernel_surface

    def initial_wavefield_plot(self, model, plot_type="Forward"):
        """
        A function to initialize the the plot for wave
        propagation visulizing

        Parameters
        ----------
            plot_type: string optional = "Forward"
                Specify if we want to show Forward modelloing or Backward.

        """
        key = [*model][0]
        show_purpose = np.zeros((self.tnz - 2 * self.npml, self.tnx - 2 * self.npml))
        if plot_type == "Forward":
            fig, ax = plt.subplots(1, 1)
            self.__im0 = ax.imshow(model[key][self.npml:self.tnz - self.npml, self.npml:self.tnx - self.npml], cmap='jet',
                                   vmin=show_purpose.min())
            fig.colorbar(self.__im0, extend='both', label=key, shrink=0.3)
            self.__im0 = ax.imshow(show_purpose, alpha=.65, cmap="seismic")

        elif plot_type == "Backward":
            fig, ax = plt.subplots(1, 2)
            self.__im1 = ax[1].imshow(show_purpose)
            self.__im0 = ax[0].imshow(show_purpose)
        self.__stitle = fig.suptitle('')

    def plot_propagation(self, wave1, t, wave2=None):
        """
        This function is used to shpw the propagation wave with time.

        Parameters
        ----------

        wave1 : float32
            The wave that we are going to show

        t : float32
            Time step

        wave2 : float32, optional = None
            The second wave which is used when we want to show the propagation
            of backward wave as wave1 and adjoint wave as wave2.

        """

        wave1 = wave1[self.npml:self.tnz - self.npml, self.npml:self.tnx - self.npml]

        self.__im0.set_data(wave1)  # [self.Npml:self.TNz - self.Npml, self.Npml:self.TNx - self.Npml])
        self.__im0.set_clim(wave1.min(), wave1.max())

        if wave2 is not None:
            wave2 = wave2[self.npml:self.tnz - self.npml, self.npml:self.tnx - self.npml]
            self.__im1.set_data(wave2)
            self.__im1.set_clim(wave2.min() / 20, wave2.max() / 20)
        self.__stitle.set_text(
            't = {0:6.3f} (st. no {1:d}/{2:d})'.format(t * self.dt, t + 1, self.nt_ext))
        plt.pause(0.1)


    def elastic_buffers(self, model):
        '''
        Model hast contain vp, vs, and rho
        '''

        self.mu = model['rho'] * (model['vs'] ** 2)

        self.lam = model['rho'] * (model['vp'] ** 2) - 2 * self.mu

        self.rho = model['rho']

        self.vp = model['vp']

        self.vs = model['vs']

        self.rho_b = cl.Buffer(self.ctx, self.mf.COPY_HOST_PTR,
                               hostbuf=1 / model['rho'])

        self.mu_b = cl.Buffer(self.ctx, self.mf.COPY_HOST_PTR,
                              hostbuf=self.mu)
        self.lam_b = cl.Buffer(self.ctx, self.mf.COPY_HOST_PTR,
                               hostbuf=self.lam)


class WavePropagator(WavePreparation):
    """
    wave_propagator is a class to handle the forward modeling and gradient calculation.

    [extended_summary]

    Parameters
    ----------
    inpa : dict
        A dictionary including most of the required inputs
    src : class
        Source object
    rec_loc : ndarray
        Location of the receivers
    model_shape : tuple
        Shape of the model
    n_well_rec: int
        Number of receivers in the well
    chpr : percentage
        Checkpoint ratio in percentage
    component:
        Seismic output
    """
    def __init__(self, inpa, src, rec_loc, 
                 model_shape, components=0, 
                 n_well_rec=0, chpr=0):
        WavePreparation.__init__(self, inpa=inpa, src=src, 
                                 rec_loc=rec_loc, model_shape=model_shape, 
                                 components=components, 
                                 n_well_rec=n_well_rec, chpr=chpr)

    def __enqueue(self, kernel):
        """Launch a kernel whose arguments were bound once with set_args."""
        cl.enqueue_nd_range_kernel(self.queue, kernel,
                                   (self.tnx, self.tnz, int(self.ns)), None)

    def __bind_forward(self):
        coeff = np.int32(+1)
        self.prg.update_vel.set_args(
            coeff, self.vx_b, self.vz_b, self.taux_b, self.tauz_b, self.tauxz_b,
            self.rho_b, self.vdx_pml_b, self.vdz_pml_b)
        self.prg.update_tau.set_args(
            coeff, self.vx_b, self.vz_b, self.taux_b, self.tauz_b, self.tauxz_b,
            self.lam_b, self.mu_b, self.vdx_pml_b, self.vdz_pml_b)

    def __bind_gradient(self):
        coeff = np.int32(-1)
        self.prg.update_tau.set_args(
            coeff, self.vx_b, self.vz_b, self.taux_b, self.tauz_b, self.tauxz_b,
            self.lam_b, self.mu_b, self.vdx_pml_b, self.vdz_pml_b)
        self.prg.update_vel.set_args(
            coeff, self.vx_b, self.vz_b, self.taux_b, self.tauz_b, self.tauxz_b,
            self.rho_b, self.vdx_pml_b, self.vdz_pml_b)
        self.prg.Adj_update_tau.set_args(
            self.avx_b, self.avz_b, self.ataux_b, self.atauz_b, self.atauxz_b,
            self.rho_b, self.vdx_pml_b, self.vdz_pml_b)
        self.prg.Adj_update_v.set_args(
            self.avx_b, self.avz_b, self.ataux_b, self.atauz_b, self.atauxz_b,
            self.lam_b, self.mu_b, self.vdx_pml_b, self.vdz_pml_b)
        self.prg.Grad.set_args(
            self.vx_b, self.vz_b, self.taux_b, self.tauz_b, self.tauxz_b,
            self.avx_b, self.avz_b, self.ataux_b, self.atauz_b, self.atauxz_b,
            self.lam_b, self.mu_b, self.rho_b,
            self.Gmu_b, self.g_mu_precond_b, self.Glam_b, self.g_lam_precond_b,
            self.Grho_b, self.g_rho_precond_b)
        self.prg.DampAtau.set_args(
            self.ataux_b, self.atauz_b, self.atauxz_b,
            self.vdx_pml_b, self.vdz_pml_b)
        self.prg.Adj_update_v_x.set_args(
            self.avx_b, self.avz_b, self.ataux_b, self.atauz_b, self.atauxz_b,
            self.lam_b, self.mu_b, self.vdx_pml_b, self.vdz_pml_b)
        self.prg.Adj_update_tau_x.set_args(
            self.avx_b, self.avz_b, self.ataux_b, self.atauz_b, self.atauxz_b,
            self.rho_b)
        self.adjoint_size = ((self.n_surface_rec, int(self.ns)) if self.acq_type == 1
                             else (self.tnz, self.tnx, int(self.ns)))
        self.prg.Adj_injSrc.set_args(
            self.avx_b, self.avz_b, self.ataux_b, self.atauz_b, self.atauxz_b,
            self.res_vx_b, self.res_vz_b, self.res_taux_b, self.res_tauz_b,
            self.res_tauxz_b, self.dxr, np.int32(0))
        for nm in ("Adj_injSrcLeft", "Adj_injSrcRight", "Adj_injSrcSurface"):
            getattr(self.prg, nm).set_args(
                self.avx_b, self.avz_b, self.ataux_b, self.atauz_b, self.atauxz_b,
                self.res_vx_b, self.res_vz_b, self.res_taux_b, self.res_tauz_b,
                self.res_tauxz_b, self.dxr, np.int32(0))

        self.prg.GradAll.set_args(
            self.vx_b, self.vz_b, self.taux_b, self.tauz_b, self.tauxz_b,
            self.avx_b, self.avz_b, self.ataux_b, self.atauz_b, self.atauxz_b,
            self.lam_b, self.mu_b, self.rho_b,
            self.Gmu_b, self.g_mu_precond_b, self.Glam_b, self.g_lam_precond_b,
            self.Grho_b, self.g_rho_precond_b)

    def __bind_source(self):
        self.prg.injSrc.set_args(
            self.vx_b, self.vz_b, self.taux_b, self.tauz_b, self.tauxz_b,
            self.seismogramid_vx_b, self.seismogramid_vz_b,
            self.seismogramid_taux_b, self.seismogramid_tauz_b,
            self.seismogramid_tauxz_b, self.dxr,
            self.srcx_b, self.srcz_b,
            np.float32(0), np.float32(0), np.float32(0), np.float32(0),
            np.int32(0))
        if self.acq_type == 2:
            self.prg.injSrcOnly.set_args(
                self.vx_b, self.vz_b,
                self.taux_b, self.tauz_b, self.tauxz_b,
                self.srcx_b, self.srcz_b,
                np.float32(0), np.float32(0), np.float32(0), np.float32(0))

    def forward_propagator(self, model):
        """ This function is in charge of forward modelling for acoustic case

        Parameters
        ---------
            model: dictionary
                A dictionary containing p-wave velocity and density

        """
        coeff = np.int32(+1)
        self.__bind_forward()

        if self.forward_show:
            self.initial_wavefield_plot(model)

        self.prg.MakeAllZero(self.queue, (self.tnz, self.tnx, int(self.ns)), None,
                             self.vx_b, self.vz_b,
                             self.taux_b, self.tauz_b, self.tauxz_b
                             )

        self.__kernel(coeff)

        return self.seismogram
    
    def __injSrc(self, t):
        src_kv_x, src_kv_z, src_kt_x, src_kt_z, src_kt_xz = np.float32(self.src(t))
        if self.acq_type == 2:
            # Deterministic ordering: inject the source first, then record the
            # receivers with zero-amplitude injection (avoids the co-located
            # source/receiver race present in the single-kernel form).
            inj = self.prg.injSrcOnly
            inj.set_arg(7, np.float32(src_kv_x))
            inj.set_arg(8, np.float32(src_kv_z))
            inj.set_arg(9, np.float32(src_kt_x))
            inj.set_arg(10, np.float32(src_kt_z))
            cl.enqueue_nd_range_kernel(self.queue, inj, (self.tnz, self.tnx, int(self.ns)), None)
            src_kv_x = src_kv_z = src_kt_x = src_kt_z = np.float32(0)
        kernel = self.prg.injSrc
        kernel.set_arg(13, np.float32(src_kv_x))
        kernel.set_arg(14, np.float32(src_kv_z))
        kernel.set_arg(15, np.float32(src_kt_x))
        kernel.set_arg(16, np.float32(src_kt_z))
        kernel.set_arg(17, np.int32(t))
        # The surface kernel uses one work item per receiver plus one for the source.
        size = ((self.n_surface_rec + 1, int(self.ns)) if self.acq_type == 1
                else (self.tnz, self.tnx, int(self.ns)))
        cl.enqueue_nd_range_kernel(self.queue, kernel, size, None)
        
    def __subSrc(self, t):
        """Subtract the forward source injection while unwinding between checkpoints."""
        src_kv_x, src_kv_z, src_kt_x, src_kt_z, _ = np.float32(self.src(t))
        kernel = self.prg.injSrc
        kernel.set_arg(13, np.float32(-src_kv_x))
        kernel.set_arg(14, np.float32(-src_kv_z))
        kernel.set_arg(15, np.float32(-src_kt_x))
        kernel.set_arg(16, np.float32(-src_kt_z))
        kernel.set_arg(17, np.int32(t))
        size = ((self.n_surface_rec + 1, int(self.ns)) if self.acq_type == 1
                else (self.tnz, self.tnx, int(self.ns)))
        cl.enqueue_nd_range_kernel(self.queue, kernel, size, None)

    def __update_fwd(self, coeff):
        self.__enqueue(self.prg.update_vel)
        self.__enqueue(self.prg.update_tau)
            
    def __kernel(self, coeff=+1):
        showpurose = np.zeros((self.tnz, self.tnx), dtype=np.float32)
        chpc = 0
        t_src = 0
        self.__bind_source()
        block = int(self.ns) * self.checkpoint_bytes
        for t in np.arange(self.nt):
            if t % self.dt_scale == 0:
                self.__injSrc(np.int32(t_src))
                t_src += 1

            self.__update_fwd(coeff=coeff)

            if t in self.chp:
                offset = chpc * block
                for key, buffer in (("vx", self.vx_b), ("vz", self.vz_b),
                                    ("taux", self.taux_b), ("tauz", self.tauz_b),
                                    ("tauxz", self.tauxz_b)):
                    cl.enqueue_copy(self.queue, self.W_b[key], buffer,
                                    dst_offset=offset, byte_count=block)
                chpc += 1


            if self.forward_show and np.remainder(t, 20) == 0:
                cl.enqueue_copy(self.queue, showpurose, self.vx_b,
                                byte_count=showpurose.nbytes)
                self.plot_propagation(showpurose, t)
        self.make_seismogram()
        
    def __adjoint_modelling_per_source(self, res):
        self.prg.MakeGradZero(self.queue, (self.tnz, self.tnx), None,
                              self.Gmu_b, self.Glam_b, self.Grho_b,
                              self.g_mu_precond_b, self.g_lam_precond_b, self.g_rho_precond_b)

        self.prg.MakeAllZero(self.queue, (self.tnz, self.tnx, int(self.ns)), None,
                             self.vx_b, self.vz_b,
                             self.taux_b, self.tauz_b, self.tauxz_b)

        self.prg.MakeAllZero(self.queue, (self.tnz, self.tnx, int(self.ns)), None,
                             self.avx_b, self.avz_b,
                             self.ataux_b, self.atauz_b, self.atauxz_b)

        self.__kernel_gradient(res)

    def __upload_residual(self, res):
        """Upload the full multi-shot residual once; kernels index by time and shot."""
        for key, buffer in (("vx", self.res_vx_b), ("vz", self.res_vz_b),
                            ("taux", self.res_taux_b), ("tauz", self.res_tauz_b),
                            ("tauxz", self.res_tauxz_b)):
            data = np.ascontiguousarray(res[key], dtype=np.float32)
            cl.enqueue_copy(self.queue, buffer, data)

    def __addStressSrc(self, ts):
        src_kv_x, src_kv_z, src_kt_x, src_kt_z, _ = np.float32(self.src(int(ts)))
        self.prg.AddStressSrc.set_args(
            self.taux_b, self.tauz_b, self.srcx_b, self.srcz_b,
            np.float32(src_kt_x), np.float32(src_kt_z))
        cl.enqueue_nd_range_kernel(self.queue, self.prg.AddStressSrc,
                                   (self.tnz, self.tnx, int(self.ns)), None)

    def __kernel_gradient(self, res, coeff=-1):
        if self.nchp == self.nt and self.chp[0] == 0 and self.chp[-1] == self.nt - 1:
            self.__kernel_gradient_exact(res)
        else:
            self.__kernel_gradient_legacy(res, coeff)

    def __kernel_gradient_exact(self, res):
        self.__upload_residual(res)
        block = int(self.ns) * self.checkpoint_bytes
        make_wave = (self.tnz, self.tnx, int(self.ns))
        for t in range(self.nt - 1, -1, -1):
            off_t = t * block
            for key, buffer in (("vx", self.vx_b), ("vz", self.vz_b)):
                cl.enqueue_copy(self.queue, buffer, self.W_b[key],
                                src_offset=off_t, byte_count=block)
            if t > 0:
                off_prev = (t - 1) * block
                for key, buffer in (("taux", self.taux_b), ("tauz", self.tauz_b),
                                    ("tauxz", self.tauxz_b)):
                    cl.enqueue_copy(self.queue, buffer, self.W_b[key],
                                    src_offset=off_prev, byte_count=block)
            else:
                self.prg.MakeAllZero(self.queue, make_wave, None,
                                     self.vx_b, self.vz_b,
                                     self.taux_b, self.tauz_b, self.tauxz_b)
                for key, buffer in (("vx", self.vx_b), ("vz", self.vz_b)):
                    cl.enqueue_copy(self.queue, buffer, self.W_b[key],
                                    src_offset=off_t, byte_count=block)
            if t % self.dt_scale == 0:
                self.__addStressSrc(t // self.dt_scale)
            self.__enqueue(self.prg.DampAtau)
            self.__enqueue(self.prg.Adj_update_v_x)
            cl.enqueue_nd_range_kernel(self.queue, self.prg.GradAll,
                                       (self.tnx, self.tnz), None)
            self.__enqueue(self.prg.Adj_update_tau_x)
            if t % self.dt_scale == 0:
                ts = int(t // self.dt_scale)
                if self.acq_type == 2:
                    ns = int(self.ns)
                    for nm, nrec in (("Adj_injSrcLeft", int(self.n_well_rec)),
                                     ("Adj_injSrcRight", int(self.n_well_rec)),
                                     ("Adj_injSrcSurface", int(self.n_surface_rec))):
                        kernel = getattr(self.prg, nm)
                        kernel.set_arg(11, np.int32(ts))
                        cl.enqueue_nd_range_kernel(self.queue, kernel, (nrec, ns), None)
                else:
                    self.prg.Adj_injSrc.set_arg(11, np.int32(ts))
                    cl.enqueue_nd_range_kernel(self.queue, self.prg.Adj_injSrc,
                                               self.adjoint_size, None)

    def __kernel_gradient_legacy(self, res, coeff=-1):
        chpc = self.nchp - 1

        coeff = np.int32(coeff)
        self.__upload_residual(res)

        vx_show = np.zeros((self.tnz, self.tnx), dtype=np.float32)
        adj_vx_show = np.zeros((self.tnz, self.tnx), dtype=np.float32)
        block = int(self.ns) * self.checkpoint_bytes

        t_src = np.int32(self.nt_ext)
        # time loop
        for t in range(self.nt - 1, 0, -1):  # range(self.nt-1,self.nt-2,-1):#
            if t == self.chp[chpc]:
                offset = chpc * block
                for key, buffer in (("vx", self.vx_b), ("vz", self.vz_b),
                                    ("taux", self.taux_b), ("tauz", self.tauz_b),
                                    ("tauxz", self.tauxz_b)):
                    cl.enqueue_copy(self.queue, buffer, self.W_b[key],
                                    src_offset=offset, byte_count=block)
                chpc -= 1

            else:
                """ Backward propagation  """
                self.__enqueue(self.prg.update_tau)
                self.__enqueue(self.prg.update_vel)
                if t % self.dt_scale == 0:
                    self.__subSrc(np.int32(t // self.dt_scale))

            """ Adjoint modeling """
            if t % self.dt_scale == 0:
                self.prg.Adj_injSrc.set_arg(11, np.int32(t_src - 1))
                cl.enqueue_nd_range_kernel(self.queue, self.prg.Adj_injSrc,
                                           self.adjoint_size, None)
                t_src -= 1

            self.__enqueue(self.prg.Adj_update_tau)
            self.__enqueue(self.prg.Adj_update_v)
            # Grad keeps one launch for all shots: it accumulates into shared
            # gradient buffers in shot order, matching the original summation.
            cl.enqueue_nd_range_kernel(self.queue, self.prg.Grad,
                                       (self.tnx, self.tnz), None)

            # Plotting wave propagation
            if self.backward_show and (np.remainder(t, 20) == 0 or t == self.nt_ext - 2):
                cl.enqueue_copy(self.queue, vx_show, self.taux_b,
                                byte_count=vx_show.nbytes)

                cl.enqueue_copy(self.queue, adj_vx_show, self.ataux_b,
                                byte_count=adj_vx_show.nbytes)

                self.plot_propagation(vx_show, t_src, adj_vx_show)


    def forward_modeling(self, model0, show=False):
        """
        forward_modeling performs the forward modeling.


        Parameters
        ----------
        model0 : dict
            The earth model
        show : bool, optional
            True if you desire to see the propagation of the wave, by default False

        Returns
        -------
        dict
            Seismic section
        """
        self.forward_show = show
        model = model0.copy()

        for params in model:
            # model[params] = model[params]  # To avoid sticking BC. to the original model
            model[params] = expand_model(model[params], self.tnz, self.tnx, self.npml)

        self.pml_preparation(model['vp'].max())
        self.elastic_buffers(model)
        seismo = self.forward_propagator(model)
        data = acq.seismic_section(seismo, self.components, shape=self.seismo_shape)
        return data

    def gradient(self, res, show=False, parameterization='dv'):
        """
        gradient estimates the gradient using adjoint-state method.

        Parameters
        ----------
        res : dict
            The adjoint of the derivative of ost function with respect to wavefield
        show : bool, optional
            True if you desire to see the backward wave propagation, by default False
        parameterization : str, optional
            Specify the parameterization for output, by default 'dv'

        Returns
        -------
        dict
            Gradient
        """
        self.backward_show = show
        self.adjoint_buffer_preparing()
        self.__bind_gradient()


        res = prepare_residual(res, 1)
        if show:
            self.initial_wavefield_plot({'vp':self.vp}, plot_type="Backward")

        self.__adjoint_modelling_per_source(res)

        glam, gmu, grho0 = self.gradient_reading()

        if parameterization == 'dv':
            gvp, gvs, grho = grad_lmd_to_vd(glam, gmu, grho0,
                                              self.lam[self.npml: self.tnz-self.npml, self.npml: self.tnx-self.npml],
                                              self.mu[self.npml: self.tnz-self.npml, self.npml: self.tnx-self.npml],
                                              self.rho[self.npml: self.tnz-self.npml, self.npml: self.tnx-self.npml])
            final_grad = {'vp': gaussian_filter(gvp, self.g_smooth),
                          'vs': gaussian_filter(gvs, self.g_smooth),
                          'rho': gaussian_filter(grho, self.g_smooth)
                          }
        else:
            final_grad = {'lam': gaussian_filter(glam, self.g_smooth),
                          'mu': gaussian_filter(gmu, self.g_smooth),
                          'rho': gaussian_filter(grho0, self.g_smooth)
                          }

        return final_grad


if __name__ == "__main__":
    import PyFWI.model_dataset as md
    import PyFWI.acquisition as acq
    import PyFWI.seiplot as splt
    import PyFWI.fwi as fwi
    
    GRADIENT = 1
    INVERSION = 0

    model_gen = md.ModelGenerator('louboutin') #

    model = model_gen()
    model['vs'] *=0
    # model_gen.show(['vs'])
    model_shape = model[[*model][0]].shape

    inpa = {}
    # Number of pml layers
    inpa['npml'] = 20
    inpa['pmlR'] = 1e-5
    inpa['pml_dir'] = 2
    # inpa['device'] = 0
    inpa['energy_balancing'] = False
    inpa['seisout'] = 0

    chpr = 100
    sdo = 4
    fdom = 25
    inpa['fn'] = 125
    vp = model['vp']
    D = tools.Fdm(order=sdo)
    dh = vp.min()/(D.dh_n * inpa['fn'])
    dh = 2.
    inpa['dh'] = dh

    dt = D.dt_computation(vp.max(), inpa['dh'])
    inpa['dt'] = dt

    # print(f'{dh = } ........... {dt = }')
    inpa['t'] = 0.36

    offsetx = inpa['dh'] * model_shape[1]
    depth = inpa['dh'] * model_shape[0]

    inpa['rec_dis'] = 2.  # inpa['dh']
    ns = 1
    inpa['acq_type'] = 0

    src_loc, rec_loc, n_surface_rec, n_well_rec = acq.acq_parameters(ns, inpa['rec_dis'], offsetx, depth, inpa['dh'], sdo, inpa['acq_type'])

    src = acq.Source(src_loc, inpa['dh'], inpa['dt'])
    src.Ricker(fdom)

    W = WavePropagator(inpa, src, rec_loc, model_shape, n_well_rec, chpr=0, components=inpa['seisout'])
    d_obs = W.forward_modeling(model, False)
    d_obs = prepare_residual(d_obs, 1)

    fig = plt.figure()
    ax = fig.add_subplot(1, 1, 1)
    splt.seismic_section(ax, d_obs['taux'], vmin=d_obs['taux'].min() / 5, vmax=d_obs['taux'].max() / 5)

    m0 = model_gen(vintage=1, smoothing=True)

    if GRADIENT:
        Lam = WavePropagator(inpa, src, rec_loc, model_shape, n_well_rec, chpr=chpr, components=inpa['seisout'])
        d_est = Lam.forward_modeling(m0, show=False)
        d_est = prepare_residual(d_est, 1)

        CF = tools.CostFunction('l2')
        rms, res = CF(d_est, d_obs)

        print(rms)

        grad = Lam.gradient(res, show=False)

        splt.earth_model(grad, cmap='jet')
        plt.show()
        a=1

    elif INVERSION:

        FWI = fwi.FWI(d_obs, inpa, src, rec_loc, model_shape, n_well_rec, chpr=chpr, components=4, param_functions=None)
        inverted_model, rms = FWI(m0, method=2, iter=[3], freqs=[25], n_params=1, k_0=1, k_end=2)


        splt.earth_model(inverted_model, cmap='jet')
        plt.show(block=False)

        plt.figure()
        plt.plot(rms/max(rms))
        plt.show()
