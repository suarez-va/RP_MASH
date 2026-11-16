import os
import numpy as np
import normal_mode
import utils
from numba import njit
from potential import jit_hel_kernel

def _drop_stale_jit_cache():

    #numba's on-disk cache (cache=True) is invalidated only by changes to the file that defines a
    #function, but the compiled steps below have potential.jit_hel_kernel (and the kernels it calls)
    #compiled into them. So after an edit to potential.py -- a new kernel, a changed expression --
    #the cached steps here would keep running the OLD Hamiltonian. Detect that by a content hash of
    #potential.py and delete this file's cache entries, which numba then recompiles (~seconds).
    import glob, hashlib
    here = os.path.dirname( os.path.abspath( __file__ ) )
    try:
        with open( os.path.join( here, 'potential.py' ), 'rb' ) as f:
            stamp = hashlib.sha1( f.read() ).hexdigest()
    except OSError:
        return
    dirs = [ os.path.join( here, '__pycache__' ) ]
    if( os.environ.get( 'NUMBA_CACHE_DIR' ) ):
        dirs += [ d for d, _, _ in os.walk( os.environ['NUMBA_CACHE_DIR'] ) ]
    for d in dirs:
        if( not os.path.isdir( d ) ):
            continue
        stamp_file = os.path.join( d, 'integrator.jitdeps' )
        try:
            with open( stamp_file ) as f:
                if( f.read().strip() == stamp ):
                    continue
        except OSError:
            pass
        for p in glob.glob( os.path.join( d, 'integrator._*.nb[ic]' ) ):
            try:
                os.remove( p )
            except OSError:   #already removed by a concurrent process
                pass
        try:
            tmp = f'{stamp_file}.{os.getpid()}.tmp'
            with open( tmp, 'w' ) as f:
                f.write( stamp )
            os.replace( tmp, stamp_file )
        except OSError:       #read-only dir: numba is not caching here either
            pass

_drop_stale_jit_cache()

#Convergence tolerance on |mean(mapSz)| and the iteration cap for the adaptive time-step
#bisection used by spin_magnus_adaptive
SPIN_MAGNUS_SZ_TOL   = 1e-7
SPIN_MAGNUS_MAX_ITER = 10000

class integrator():

    ###############################################################

    def __init__( self, map_rpmd, delt, intype, small_dt_ratio ):

        #map_rpmd is the mapping-rpmd class passed to the routines
        self.delt    = delt #time-step
        self.intype  = intype #integrator type
        self.small_dt_ratio = small_dt_ratio #number of steps taken to update mapping variables for given nuclear update for vv-like integrators

        #Input error check
        self.error_check( map_rpmd )

        print('Using integrator',intype,'with a time-step = ',delt)

        #Want to actually save time-derivative of nuclear momentum from step to step if doing
        #velocity-verlet, analytical, or cayley integration
        if( self.intype == 'vv' or self.intype == 'analyt' or self.intype == 'cayley'):
            self.d_nucP_for_vv = None
            print( 'Number of steps for internal mapping-variable velocity-verlet loop is = ',small_dt_ratio )

        #Initialize normal mode frequencies of ring polymer if doing analytical or cayley integration
        #Note that normal-mode frequencies are mass independent and thus are the same for all nuclei
        #Thus all normal-mode arrays are of dimension nbds
        if( self.intype == 'analyt' or self.intype == 'cayley' ):

            self.nm_freq = normal_mode.calc_normal_mode_freq( map_rpmd.beta_p, map_rpmd.nbds )

            #if using cayley integrator make additional frequency arrays
            if( self.intype == 'cayley' ):
                self.nm_freq_prod = self.delt * self.nm_freq**2
                self.nm_freq_sum  = 1 + 0.25 * self.delt * self.nm_freq_prod
                self.nm_freq_dif  = 1 - 0.25 * self.delt * self.nm_freq_prod
        
        #Want to store the last 4 derivative if using the ABM integrator
        if( self.intype == 'abm' ):
            self.prev_d_nucR = np.zeros( (4,) + map_rpmd.nucR.shape )
            self.prev_d_nucP = np.zeros( (4,) + map_rpmd.nucP.shape )
            self.prev_d_mapR = np.zeros( (4,) + map_rpmd.mapR.shape )
            self.prev_d_mapP = np.zeros( (4,) + map_rpmd.mapP.shape )

        #Initialize memory buffers for the generalized Langevin (GLE) integrator
        if( map_rpmd.langevin == 'generalized' ):
            #The initial implementation only supports a single nuclear DOF
            if( map_rpmd.nnuc != 1 ):
                print('ERROR: the generalized Langevin integrator is currently only implemented for a single nuclear DOF (nnuc=1), got nnuc =', map_rpmd.nnuc)
                exit()
            gamma   = map_rpmd.langevin_params['gamma']
            Tmem    = map_rpmd.langevin_params['Tmem']    #memory-kernel length in time (a.u.)
            Tfluc   = map_rpmd.langevin_params['Tfluc']   #fluctuating-force time window (a.u.)
            #Derive the step-count quantities the rest of the code uses (must be ints: array dimensions)
            self.Nmem  = int( np.ceil( Tmem / self.delt ) )  #number of stored memory-kernel lags
            self.Nfluc = int( Tfluc / ( 2 * self.delt ) )    #frequency-grid size for the fluctuating force (Eq. A57)

            #Ring-polymer normal-mode frequencies omega_k and renormalized omegatilde_k
            self.nm_freq = normal_mode.calc_normal_mode_freq( map_rpmd.beta_p, map_rpmd.nbds )
            self.nm_freq_renorm = np.sqrt( self.nm_freq**2 + gamma * self.nm_freq )
            #self.nm_freq_renorm = self.nm_freq

            #Friction memory kernel. Restart: reuse a saved momentum-history buffer if one is provided.
            _mp = getattr( map_rpmd, 'init_memP', None )
            if( _mp is not None ):
                if( _mp.shape != (map_rpmd.nbds, map_rpmd.nnuc, self.Nmem) ):
                    print('ERROR: init_memP shape', _mp.shape, 'does not match', (map_rpmd.nbds, map_rpmd.nnuc, self.Nmem)); exit()
                self.memP = _mp.copy()
            else:
                self.memP = np.zeros( (map_rpmd.nbds, map_rpmd.nnuc, self.Nmem), dtype=np.float64 )
            self.memK = utils.friction_kernel( np.arange( self.Nmem ) * self.delt, gamma, self.nm_freq )
            #t = 0 entry = full lag-0 kernel, 2*gamma*delta(t) discretized (2*gamma/delt) plus the
            #continuous K(0) = -gamma*omega_k. vv_outer_gle applies it with the trapezoid half-weight
            #(delt^2/4 = (delt/2) * (delt/2)), i.e. an instantaneous friction gamma + delt*K(0)/2
            self.memK[:, 0] = 2 * gamma / self.delt - gamma * self.nm_freq

            #Fluctuating force noise coefficients, drawn from the seeded GLE stream (falls back to the
            #global RNG when the object carries no seed, i.e. legacy / directly-built integrators).
            gle_rng = np.random.default_rng( getattr( map_rpmd, '_gle_seed', None ) )
            akj, bkj = utils.fluctuating_coeffs( self.delt, map_rpmd.beta_p, gamma, self.nm_freq, self.Nfluc, rng=gle_rng )

            #Precompute the full 2*Nfluc-periodic fluctuating-force trajectory once (one FFT) so each
            #step is an O(nbds) lookup instead of an O(Nfluc) sinusoid sum (utils.fluctuating_force_series)
            self.Ffluci = utils.fluctuating_force_series( akj, bkj )   #(nbds, 2*Nfluc)
            #Restart: reuse a saved noise trajectory + phase offset so the colored noise continues seamlessly.
            _ff = getattr( map_rpmd, 'init_Ffluci', None )
            if( _ff is not None ):
                if( _ff.shape != self.Ffluci.shape ):
                    print('ERROR: init_Ffluci shape', _ff.shape, 'does not match', self.Ffluci.shape); exit()
                self.Ffluci = _ff.copy()

        #Stochastic-Langevin noise stream (seeded child stream if the object carries a seed, else entropy)
        self.rng = np.random.default_rng( getattr( map_rpmd, '_integ_seed', None ) )

    ###############################################################

    def onestep( self, map_rpmd, step ):

        #Wrapper subroutine to choose appropriate integrator to integrate
        #equations of motion by one time-step

        if( self.intype == 'rk4' ):
            self.rk4( map_rpmd )
        elif( self.intype == 'abm' ):
            self.abm( map_rpmd, step )
        elif( self.intype == 'vv' or self.intype == 'analyt' or self.intype == 'cayley' ):
            if (map_rpmd.langevin is None):
                self.vv_outer( map_rpmd, step )
            elif (map_rpmd.langevin == 'stochastic'):
                self.vv_outer_langevin( map_rpmd, step)
            elif (map_rpmd.langevin == 'generalized'):
                self.vv_outer_gle( map_rpmd, step)
        elif( self.intype == 'spin_magnus'):
                self.spin_magnus( map_rpmd, step )
        elif( self.intype == 'spin_magnus_adaptive'):
                self.spin_magnus_adaptive( map_rpmd, step )

    ###############################################################

    def rk4( self, map_rpmd ):

        #Integrate EOM using 4th order runge-kutta
        #Note that step isn't used in this routine

        #Copy initial positions and momenta at time t
        init_nucR = np.copy( map_rpmd.nucR )
        init_nucP = np.copy( map_rpmd.nucP )
        init_mapR = np.copy( map_rpmd.mapR )
        init_mapP = np.copy( map_rpmd.mapP )

        #obtain k1 vectors
        k1_nucR, k1_nucP, k1_mapR, k1_mapP = map_rpmd.get_timederivs()

        #obtain k2 vectors
        map_rpmd.nucR = init_nucR + 0.5 * self.delt * k1_nucR
        map_rpmd.nucP = init_nucP + 0.5 * self.delt * k1_nucP
        map_rpmd.mapR = init_mapR + 0.5 * self.delt * k1_mapR
        map_rpmd.mapP = init_mapP + 0.5 * self.delt * k1_mapP

        k2_nucR, k2_nucP, k2_mapR, k2_mapP = map_rpmd.get_timederivs()

        #obtain k3 vectors
        map_rpmd.nucR = init_nucR + 0.5 * self.delt * k2_nucR
        map_rpmd.nucP = init_nucP + 0.5 * self.delt * k2_nucP
        map_rpmd.mapR = init_mapR + 0.5 * self.delt * k2_mapR
        map_rpmd.mapP = init_mapP + 0.5 * self.delt * k2_mapP

        k3_nucR, k3_nucP, k3_mapR, k3_mapP = map_rpmd.get_timederivs()

        #obtain k4 vectors
        map_rpmd.nucR = init_nucR + 1.0 * self.delt * k3_nucR
        map_rpmd.nucP = init_nucP + 1.0 * self.delt * k3_nucP
        map_rpmd.mapR = init_mapR + 1.0 * self.delt * k3_mapR
        map_rpmd.mapP = init_mapP + 1.0 * self.delt * k3_mapP

        k4_nucR, k4_nucP, k4_mapR, k4_mapP = map_rpmd.get_timederivs()

        #update new positions/momenta using RK4
        map_rpmd.nucR = init_nucR + 1.0/6.0 * self.delt * ( k1_nucR + 2.0*k2_nucR + 2.0*k3_nucR + k4_nucR )
        map_rpmd.nucP = init_nucP + 1.0/6.0 * self.delt * ( k1_nucP + 2.0*k2_nucP + 2.0*k3_nucP + k4_nucP )
        map_rpmd.mapR = init_mapR + 1.0/6.0 * self.delt * ( k1_mapR + 2.0*k2_mapR + 2.0*k3_mapR + k4_mapR )
        map_rpmd.mapP = init_mapP + 1.0/6.0 * self.delt * ( k1_mapP + 2.0*k2_mapP + 2.0*k3_mapP + k4_mapP )

    ###############################################################

    def vv_outer( self, map_rpmd, step ):

        #Outer loop to integrate EOM using velocity-verlet like algorithms
        #This includes pengfei's implementation, and the analtyical and cayley modification of it

        #If initial step of dynamics need to initialize electronic hamiltonian
        #and derivative of nuclear momentum (aka the force on the nuclei)
        #NOTE: moving forward these calls may need to be generalized to allow for other types of methods
        if( step == 0 ):
            map_rpmd.potential.calc_Hel( map_rpmd.nucR )
            if( self.intype == 'vv' ):
                self.d_nucP_for_vv = map_rpmd.get_timederiv_nucP(intRP_bool=True)
            else:
                self.d_nucP_for_vv = map_rpmd.get_timederiv_nucP(intRP_bool=False)

        #Update nuclear momentum by 1/2 a time-step
        self.update_vv_nucP( map_rpmd )

        #Update mapping variables by 1/2 a time-step
        if(map_rpmd.spin_map==True):
            self.update_vv_mapS( map_rpmd )
        else:
            self.update_vv_mapRP( map_rpmd )

        #Update nuclear position for full time-step
        if( self.intype == 'vv' ):
            self.update_vv_nucR( map_rpmd )
        elif( self.intype == 'analyt' ):
            self.update_analyt_nucR( map_rpmd )
        elif( self.intype == 'cayley' ):
            self.update_cayley_nucR( map_rpmd )

        #Update electronic Hamiltonian given new position
        #NOTE: Moving forward this call may need to be generalized to allow for other types of methods
        map_rpmd.potential.calc_Hel( map_rpmd.nucR )

        #Update mapping variables by 1/2 a time-step
        if(map_rpmd.spin_map==True):
            self.update_vv_mapS( map_rpmd )
        else:
            self.update_vv_mapRP( map_rpmd )

        #Calculate derivative of nuclear momentum at new time-step (aka the force on the nuclei)
        #Don't include contribution from internal modes of ring-polymer if doing analyt or cayley
        if( self.intype == 'vv' ):
            self.d_nucP_for_vv = map_rpmd.get_timederiv_nucP(intRP_bool=True)
        else:
            self.d_nucP_for_vv = map_rpmd.get_timederiv_nucP(intRP_bool=False)

        #Update nuclear momentum to full time-step
        self.update_vv_nucP( map_rpmd )

    def vv_outer_langevin( self, map_rpmd, step ):
        #Outer loop to integrate EOM using velocity-verlet like algorithms
        #This includes pengfei's implementation, and the analtyical and cayley modification of it

        #If initial step of dynamics need to initialize electronic hamiltonian
        #and derivative of nuclear momentum (aka the force on the nuclei)
        #NOTE: moving forward these calls may need to be generalized to allow for other types of methods
        if( step == 0 ):
            map_rpmd.potential.calc_Hel( map_rpmd.nucR )
            if( self.intype == 'vv' ):
                self.d_nucP_for_vv = map_rpmd.get_timederiv_nucP(intRP_bool=True)
            else:
                self.d_nucP_for_vv = map_rpmd.get_timederiv_nucP(intRP_bool=False)

        #Generate two random numbers with zero mean and unit width
        theta = self.rng.normal(0.0, 1.0, size=(map_rpmd.nbds, map_rpmd.nnuc))
        zeta  = self.rng.normal(0.0, 1.0, size=(map_rpmd.nbds, map_rpmd.nnuc))
        
        gamma = map_rpmd.langevin_params['gamma']
        sigma = np.sqrt(2*gamma/map_rpmd.beta_p/map_rpmd.mass)

        #Update nuclear momentum by 1/2 a time-step
        #self.update_vv_nucP( map_rpmd )
        map_rpmd.nucP += 0.5 * ( self.delt * self.d_nucP_for_vv
                                - gamma * map_rpmd.nucP * self.delt + map_rpmd.mass * sigma * zeta * np.sqrt(self.delt)
                                - 0.25 * gamma * self.delt**2 * (self.d_nucP_for_vv - gamma * map_rpmd.nucP )
                                - 0.5 * map_rpmd.mass * sigma * self.delt**1.5 * (0.5*zeta + 1/np.sqrt(3)*theta))
        
        #Update mapping variables by 1/2 a time-step
        if(map_rpmd.spin_map==True):
            self.update_vv_mapS( map_rpmd )
        else:
            self.update_vv_mapRP( map_rpmd )

        #Update nuclear position for full time-step
        if( self.intype == 'vv' ):
            self.update_vv_nucR( map_rpmd )
        elif( self.intype == 'analyt' ):
            self.update_analyt_nucR( map_rpmd )
        elif( self.intype == 'cayley' ):
            self.update_cayley_nucR( map_rpmd )
        #Add the extra terms
        map_rpmd.nucR += sigma * theta * self.delt**1.5 / 2 /np.sqrt(3)

        #Update electronic Hamiltonian given new position
        #NOTE: Moving forward this call may need to be generalized to allow for other types of methods
        map_rpmd.potential.calc_Hel( map_rpmd.nucR )

        #Update mapping variables by 1/2 a time-step
        if(map_rpmd.spin_map==True):
            self.update_vv_mapS( map_rpmd )
        else:
            self.update_vv_mapRP( map_rpmd )

        #Calculate derivative of nuclear momentum at new time-step (aka the force on the nuclei)
        #Don't include contribution from internal modes of ring-polymer if doing analyt or cayley
        if( self.intype == 'vv' ):
            self.d_nucP_for_vv = map_rpmd.get_timederiv_nucP(intRP_bool=True)
        else:
            self.d_nucP_for_vv = map_rpmd.get_timederiv_nucP(intRP_bool=False)

        #Update nuclear momentum to full time-step
        map_rpmd.nucP += 0.5 * ( self.delt * self.d_nucP_for_vv
                                - gamma * map_rpmd.nucP * self.delt + map_rpmd.mass * sigma * zeta * np.sqrt(self.delt)
                                - 0.25 * gamma * self.delt**2 * (self.d_nucP_for_vv - gamma * map_rpmd.nucP )
                                - 0.5 * map_rpmd.mass * sigma * self.delt**1.5 * (0.5*zeta + 1/np.sqrt(3)*theta))

    def vv_outer_gle( self, map_rpmd, step ):
        #If initial step, initialize Hamiltonian, force, and memP
        if( step == 0 ):
            map_rpmd.potential.calc_Hel( map_rpmd.nucR )
            self.d_nucP = map_rpmd.get_timederiv_nucP(intRP_bool=False)
            self.d_nucP_nm = np.zeros( [map_rpmd.nbds, map_rpmd.nnuc] )
            self.Fdiss = np.zeros( [map_rpmd.nbds, map_rpmd.nnuc] )
            self.Ffluc = np.zeros( [map_rpmd.nbds, map_rpmd.nnuc] )
            for i in range( map_rpmd.nnuc ):
                #Initial dissipative force from the CURRENT history buffer, computed BEFORE seeding the
                #newest slot: a zero memP (fresh run) gives exactly zero, a carried init_memP (restart)
                #gives the full-history memory convolution -- same formula as the per-step update below.
                self.Fdiss[:,i] = -1/map_rpmd.mass[i]*np.sum(self.memK[:,1:]*self.memP[:,i,1:][:,::-1], axis=1)*self.delt
                self.memP[:,i,-1] = normal_mode.real_to_normal_mode( map_rpmd.nucP[:,i] )
                self.d_nucP_nm[:,i] = normal_mode.real_to_normal_mode(self.d_nucP[:,i])
                self.Ffluc[:,i] = self.Ffluci[:, 0]

        #Get normal-mode coordinates for GLE algorithm
        nucR_nm = np.zeros( [map_rpmd.nbds, map_rpmd.nnuc] )
        nucP_nm = np.zeros( [map_rpmd.nbds, map_rpmd.nnuc] )
        for i in range( map_rpmd.nnuc ):
            nucR_nm[:,i] = normal_mode.real_to_normal_mode( map_rpmd.nucR[:,i] )
            nucP_nm[:,i] = normal_mode.real_to_normal_mode( map_rpmd.nucP[:,i] )

        #Update nuclear momentum by 1/2 a time-step
        for i in range( map_rpmd.nnuc ):
            #nucP_nm[:,i] *= (1.0 - self.delt**2/(2*map_rpmd.mass[i])*self.memK[:,0])
            nucP_nm[:,i] *= (1.0 - self.delt**2/(4*map_rpmd.mass[i])*self.memK[:,0])
            nucP_nm[:,i] += 0.5 * self.delt * (self.Fdiss[:,i] + self.Ffluc[:,i])
            nucP_nm[:,i] += 0.5 * self.delt * (self.d_nucP_nm[:,i] - map_rpmd.mass[i]*self.nm_freq_renorm**2*nucR_nm[:,i])
            map_rpmd.nucP[:,i] = normal_mode.normal_mode_to_real( nucP_nm[:,i] )

        #Update mapping variables by 1/2 a time-step
        if(map_rpmd.spin_map==True):
            self.update_vv_mapS( map_rpmd )
        else:
            self.update_vv_mapRP( map_rpmd )

        #Update nuclear position for full time-step, update Hamiltonian and forces
        for i in range( map_rpmd.nnuc ):
            nucR_nm[:,i] += self.delt / map_rpmd.mass[i] * nucP_nm[:,i]
            map_rpmd.nucR[:,i] = normal_mode.normal_mode_to_real( nucR_nm[:,i] )
        map_rpmd.potential.calc_Hel( map_rpmd.nucR )
        self.d_nucP = map_rpmd.get_timederiv_nucP(intRP_bool=False)
        for i in range( map_rpmd.nnuc ):
            self.d_nucP_nm[:,i] = normal_mode.real_to_normal_mode(self.d_nucP[:,i])
            self.Fdiss[:,i] = -1/map_rpmd.mass[i]*np.sum(self.memK[:,1:]*self.memP[:,i,1:][:,::-1], axis=1)*self.delt
            self.Ffluc[:,i] = self.Ffluci[:, (step+1) % (2*self.Nfluc)]

        #Update mapping variables by 1/2 a time-step
        if(map_rpmd.spin_map==True):
            self.update_vv_mapS( map_rpmd )
        else:
            self.update_vv_mapRP( map_rpmd )

        #Update nuclear momentum to full time-step
        for i in range( map_rpmd.nnuc ):
            nucP_nm[:,i] += 0.5 * self.delt * (self.d_nucP_nm[:,i] - map_rpmd.mass[i]*self.nm_freq_renorm**2*nucR_nm[:,i])
            nucP_nm[:,i] += 0.5 * self.delt * (self.Fdiss[:,i] + self.Ffluc[:,i])
            #nucP_nm[:,i] *= 1/(1.0 + self.delt**2/(2*map_rpmd.mass[i])*self.memK[:,0])
            nucP_nm[:,i] *= 1/(1.0 + self.delt**2/(4*map_rpmd.mass[i])*self.memK[:,0])
            map_rpmd.nucP[:,i] = normal_mode.normal_mode_to_real( nucP_nm[:,i] )

        #Roll the momentum-history buffer: discard the oldest lag (memP[:,:,0]), shift every entry to
        #the next-older slot, and insert the new current momentum P^(i+1) = nucP_nm at lag -1.
        #Transform the fully GLE-updated normal-mode momentum back to the real-space nucP.
        self.memP = np.roll( self.memP, -1, axis=2 ); self.memP[:,:,-1] = nucP_nm

    # ==================================================================================
    # ARCHIVED: remote (cchrisricky / ziying-cao) generalized-Langevin integrator, kept
    # for reference from origin/main's 'Updating GLE' commit. NOT wired into onestep(),
    # and NON-FUNCTIONAL in this build: it needs map_rpmd.friction_kernel / nucP_arr (the
    # old jv/struve Bessel-Struve memory kernel), which we intentionally dropped in favor
    # of utils.friction_kernel + the vv_outer_gle implementation above.
    # ==================================================================================

    def vv_outer_GLE( self, map_rpmd, step ):
                
        #print('running step', step)
        gamma = map_rpmd.langevin
        #Generate the random fluctuation force using the formula in the interpolation paper
        N_grid = 1000 #The grid number of random force calculation
        delt_omega = np.pi/N_grid/self.delt
        omega_arr = np.arange(0, N_grid+1) * (step+1)*np.pi/N_grid

        #Outer loop to integrate EOM using velocity-verlet like algorithms with generalized Langevin friction
        #Using the normal-mode integrator
        if( step == 0 ):
            map_rpmd.potential.calc_Hel( map_rpmd.nucR )
            if( self.intype == 'vv' ):
                self.d_nucP_for_vv = map_rpmd.get_timederiv_nucP(intRP_bool=True)
            else:
                self.d_nucP_for_vv = map_rpmd.get_timederiv_nucP(intRP_bool=False)

            #Generate two random numbers with zero mean and unit width
            theta = self.rng.normal(0.0, 1.0, size=(N_grid+1, map_rpmd.nbds, map_rpmd.nnuc))
            zeta  = self.rng.normal(0.0, 1.0, size=(N_grid+1, map_rpmd.nbds, map_rpmd.nnuc))

            a = theta * np.sqrt(2*gamma*delt_omega/np.pi/map_rpmd.beta_p)
            b = zeta * np.sqrt(2*gamma*delt_omega/np.pi/map_rpmd.beta_p)
            a[0] *= 0.5
            a[-1] *= 0.5
            b[0] *= 0.5
            b[-1] *= 0.5

            self.random_force = np.sum( a*np.cos(omega_arr[:, None, None]) + b*np.sin(omega_arr[:,None,None]), axis=0)
        
        #Update the thermostatted nuclear momentum
        map_rpmd.nucP *= 1 - self.delt**2/4/map_rpmd.mass * map_rpmd.friction_kernel[0] - self.delt/2/map_rpmd.mass * gamma
        
        if step != 0:
            step_friction_kernel = np.copy(map_rpmd.friction_kernel[1:step])

            map_rpmd.nucP += -self.delt**2/map_rpmd.mass/2 * np.sum( step_friction_kernel * np.flip(map_rpmd.nucP_arr[0:step-1], axis=0), axis=0 )

        #The random force
        map_rpmd.nucP += self.delt * self.random_force / 2
 
        #Update nuclear momentum by 1/2 a time-step
        #self.update_vv_nucP( map_rpmd )
        map_rpmd.nucP += 0.5 * self.delt * self.d_nucP_for_vv
                                    
        #Update mapping variables by 1/2 a time-step
        if(map_rpmd.spin_map==True):
            self.update_vv_mapS( map_rpmd )
        else:
            self.update_vv_mapRP( map_rpmd )

        #Update nuclear position for full time-step
        if( self.intype == 'vv' ):
            self.update_vv_nucR( map_rpmd )
        elif( self.intype == 'analyt' ):
            self.update_analyt_nucR_GLE( map_rpmd )
        elif( self.intype == 'cayley' ):
            self.update_cayley_nucR_GLE( map_rpmd )

        #Update electronic Hamiltonian given new position
        #NOTE: Moving forward this call may need to be generalized to allow for other types of methods
        map_rpmd.potential.calc_Hel( map_rpmd.nucR )

        #Update mapping variables by 1/2 a time-step
        if(map_rpmd.spin_map==True):
            self.update_vv_mapS( map_rpmd )
        else:
            self.update_vv_mapRP( map_rpmd )

        #Calculate derivative of nuclear momentum at new time-step (aka the force on the nuclei)
        #Don't include contribution from internal modes of ring-polymer if doing analyt or cayley
        if( self.intype == 'vv' ):
            self.d_nucP_for_vv = map_rpmd.get_timederiv_nucP(intRP_bool=True)
        else:
            self.d_nucP_for_vv = map_rpmd.get_timederiv_nucP(intRP_bool=False)

        #Update nuclear momentum to full time-step
        map_rpmd.nucP += 0.5 * self.delt * self.d_nucP_for_vv

        #Generate two random numbers with zero mean and unit width
        theta = self.rng.normal(0.0, 1.0, size=(N_grid+1, map_rpmd.nbds, map_rpmd.nnuc))
        zeta  = self.rng.normal(0.0, 1.0, size=(N_grid+1, map_rpmd.nbds, map_rpmd.nnuc))

        a = gamma * theta * np.sqrt(delt_omega)
        b = gamma * zeta * np.sqrt(delt_omega)
        a[0] *= 0.5
        a[-1] *= 0.5
        b[0] *= 0.5
        b[-1] *= 0.5

        self.random_force = np.sum( a*np.cos(omega_arr[:, None, None]) + b*np.sin(omega_arr[:,None,None]), axis=0)

        #Update the thermostatted nuclear momentum
        
        step_friction_kernel = np.copy(map_rpmd.friction_kernel[1:step+1])

        map_rpmd.nucP += -self.delt**2/map_rpmd.mass/2 * np.sum(step_friction_kernel*np.flip(map_rpmd.nucP_arr[0:step], axis=0), axis=0)
        #The random force
        map_rpmd.nucP += self.delt * self.random_force / 2

        map_rpmd.nucP /= 1 + self.delt**2/4/map_rpmd.mass * map_rpmd.friction_kernel[0] + self.delt/2/map_rpmd.mass * gamma

        #Save the momentum to the time series
        map_rpmd.nucP_arr[step+1] = map_rpmd.nucP


    def update_analyt_nucR_GLE( self, map_rpmd  ):

        #Update nuclear position by a full time-step using analytical with the generalized Langevin friction
        #result for internal modes of ring-polymer

        gamma = map_rpmd.langevin

        nm_freq = np.sqrt(self.nm_freq**2 + self.nm_freq * gamma)

        #Transform position and velocities to normal-modes using fourier-transform
        #Note this is faster than directly diagonalizing the frequency matrix
        nucR_nm = np.zeros([map_rpmd.nbds, map_rpmd.nnuc])
        nucV_nm = np.zeros([map_rpmd.nbds, map_rpmd.nnuc])
        for i in range( map_rpmd.nnuc ):
            nucR_nm[:,i] = normal_mode.real_to_normal_mode( map_rpmd.nucR[:,i] )
            nucV_nm[:,i] = normal_mode.real_to_normal_mode( map_rpmd.nucP[:,i] / map_rpmd.mass[i] )

        #Evolve position of the zero-freq mode using velocity-verlet
        #this is the force on the centroid and accounts for the external force on the position
        #external force on momentum accounted for in update_nucP call of velocity-verlet algorithm
        nucR_nm[0,:] += nucV_nm[0,:] * self.delt

        #evolve position/velocities of all other modes using analytical result for hamonic oscillators
        #Note that all nuclei have same nm frequency
        c1 = np.copy( nucV_nm[1:,:] / nm_freq[1:,None] )
        c2 = np.copy( nucR_nm[1:,:] )
        freq_dt = nm_freq[1:] * self.delt

        nucR_nm[1:,:] = c1 * np.sin( freq_dt )[:,None] + c2 * np.cos( freq_dt )[:,None]

        nucV_nm[1:,:] = nm_freq[1:,None] * ( c1 * np.cos( freq_dt )[:,None] - c2 * np.sin( freq_dt )[:,None] )

        #Inverse transform back to real space and convert velocity back to momentum
        for i in range( map_rpmd.nnuc ):
            map_rpmd.nucR[:,i] = normal_mode.normal_mode_to_real( nucR_nm[:,i] )
            map_rpmd.nucP[:,i] = map_rpmd.mass[i] * normal_mode.normal_mode_to_real( nucV_nm[:,i] )

    ###############################################################


    def vv_outer_nuconly( self, map_rpmd, step):

        #Outer loop to integrate EOM using velocity-verlet like algorithms
        #This includes pengfei's implementation, and the analtyical and cayley modification of it

        #If initial step of dynamics need to initialize electronic hamiltonian
        #and derivative of nuclear momentum (aka the force on the nuclei)
        #NOTE: moving forward these calls may need to be generalized to allow for other types of methods
        if( step == 0 ):
            map_rpmd.potential.calc_Hel( map_rpmd.nucR )
            if( self.intype == 'vv' ):
                self.d_nucP_for_vv = map_rpmd.get_timederiv_nucP(intRP_bool=True)
            else:
                self.d_nucP_for_vv = map_rpmd.get_timederiv_nucP(intRP_bool=False)

        #Update nuclear momentum by 1/2 a time-step
        self.update_vv_nucP( map_rpmd )

        #Update mapping variables by 1/2 a time-step
        self.update_vv_mapRP( map_rpmd )

        #Update nuclear position for full time-step
        if( self.intype == 'vv' ):
            self.update_vv_nucR( map_rpmd )
        elif( self.intype == 'analyt' ):
            self.update_analyt_nucR( map_rpmd )
        elif( self.intype == 'cayley' ):
            self.update_cayley_nucR( map_rpmd )

        #Calculate derivative of nuclear momentum at new time-step (aka the force on the nuclei)
        #Don't include contribution from internal modes of ring-polymer if doing analyt or cayley
        if( self.intype == 'vv' ):
            self.d_nucP_for_vv = map_rpmd.get_timederiv_nucP(intRP_bool=True)
        else:
            self.d_nucP_for_vv = map_rpmd.get_timederiv_nucP(intRP_bool=False)

        #Update nuclear momentum to full time-step
        self.update_vv_nucP( map_rpmd )

    ###############################################################

    def spin_magnus_init( self, map_rpmd ):

        #One-time setup shared by the spin-magnus integrators: the ring-polymer normal-mode
        #frequencies (time-step independent) and the initial nuclear force that gets carried
        #into the first time-step. The time-step dependent cayley arrays are NOT built here,
        #they are built per-call in spin_magnus_step since the adaptive integrator varies the
        #time-step within a single step
        self.nm_freq = normal_mode.calc_normal_mode_freq( map_rpmd.beta_p, map_rpmd.nbds )

        #Generalized-Langevin option. The GLE buffers themselves (Nmem, Nfluc, memP, memK, Ffluci)
        #are already built in __init__ whenever map_rpmd.langevin == 'generalized'. Here we
        #renormalize the ring-polymer frequencies to omegatilde_k = sqrt(omega_k^2 + gamma*omega_k)
        #IN PLACE of nm_freq, so that every cayley array spin_magnus_step builds from self.nm_freq
        #picks up the renormalized value with no further changes to the step routine. We also seed
        #the dissipative and fluctuating forces and the momentum history the same way vv_outer_gle
        #does on its step == 0
        if( map_rpmd.langevin == 'generalized' ):
            self.gamma = map_rpmd.langevin_params['gamma']
            #must do memK this before rescaling nm_freq!
            self.memK = utils.friction_kernel( np.arange( self.Nmem ) * self.delt, self.gamma, self.nm_freq )
            self.nm_freq = np.sqrt( self.nm_freq**2 + self.gamma * self.nm_freq )
            self.Fdiss = np.zeros( [map_rpmd.nbds, map_rpmd.nnuc] )
            self.Ffluc = np.zeros( [map_rpmd.nbds, map_rpmd.nnuc] )
            for i in range( map_rpmd.nnuc ):
                #Initial dissipative force from the CURRENT history buffer, computed BEFORE seeding
                #the newest slot: a zero memP (fresh run) gives exactly zero, a carried init_memP
                #(restart) gives the full-history memory convolution
                self.Fdiss[:,i] = -1/map_rpmd.mass[i]*np.sum(self.memK[:,1:]*self.memP[:,i,1:][:,::-1], axis=1)*self.delt
                self.memP[:,i,-1] = normal_mode.real_to_normal_mode( map_rpmd.nucP[:,i] )
                self.Ffluc[:,i] = self.Ffluci[:, 0]

        map_rpmd.potential.calc_Hel( map_rpmd.nucR ); map_rpmd.potential.calc_Hel_deriv( map_rpmd.nucR )
        Hel = map_rpmd.potential.Hel; d_Hel = map_rpmd.potential.d_Hel
        map_rpmd.potential.Vbar = 0.5*(Hel[:,0,0] + Hel[:,1,1])
        map_rpmd.potential.Vz = np.sqrt(0.25*(Hel[:,0,0] - Hel[:,1,1])**2 + np.abs(Hel[:,0,1])**2)
        map_rpmd.potential.d_Vbar = 0.5*(d_Hel[:,:,0,0] + d_Hel[:,:,1,1])
        map_rpmd.potential.d_Vz = (0.25*(Hel[:,None,0,0] - Hel[:,None,1,1])*(d_Hel[:,:,0,0] - d_Hel[:,:,1,1]) + Hel[:,None,0,1]*d_Hel[:,:,0,1])/np.sqrt(0.25*(Hel[:,None,0,0] - Hel[:,None,1,1])**2 + np.abs(Hel[:,None,0,1])**2)
        self.d_nucP = -map_rpmd.potential.d_Vbar
        self.d_nucP += -map_rpmd.potential.d_Vz * np.sign(map_rpmd.mapSz)[:,None]

        #Working arrays carried on the integrator so that the step routines write into them in
        #place instead of reallocating every step. nucR_nm/nucP_nm/mapC are rebuilt from
        #map_rpmd.nucR/nucP/mapS at the top of every step, so they hold no state across steps and
        #do not need to be saved or restored by the adaptive time-step routine. d_nucP_nm does
        #carry the force across the step boundary and is part of the save/restore set.
        #mapC is a single two-component electronic coefficient vector: the magnus propagator U is
        #built from the ring-polymer centroid and is therefore the same matrix for every bead, so
        #one centroid-averaged vector is enough
        self.nucR_nm   = np.zeros( [map_rpmd.nbds, map_rpmd.nnuc] )
        self.nucP_nm   = np.zeros( [map_rpmd.nbds, map_rpmd.nnuc] )
        self.mapC      = np.zeros( 2, dtype=complex )
        self.d_nucP_nm = np.zeros( [map_rpmd.nbds, map_rpmd.nnuc] )
        for i in range( map_rpmd.nnuc ):
            self.d_nucP_nm[:,i] = normal_mode.real_to_normal_mode(self.d_nucP[:,i])

    ###############################################################

    def spin_magnus_step( self, map_rpmd, delt, step=None, probe=False, sz_sign=None ):

        #Take a single spin-magnus step of length delt. The time-step is an argument rather than
        #self.delt so that spin_magnus_adaptive can retry the step with a shorter time-step.
        #If probe is True the routine returns as soon as the mapping variables have been updated -
        #the remaining half of the step cannot change mapSz, so the adaptive bisection skips it and
        #saves the expensive calc_Hel over the full ring polymer.

        #Half time-step cayley arrays for this time-step
        nm_freq_prod = 0.5 * delt * self.nm_freq**2
        nm_freq_sum  = 1 + 0.125 * delt * nm_freq_prod
        nm_freq_dif  = 1 - 0.125 * delt * nm_freq_prod

        #Get normal-mode coordinates
        for i in range( map_rpmd.nnuc ):
            self.nucR_nm[:,i] = normal_mode.real_to_normal_mode( map_rpmd.nucR[:,i] )
            self.nucP_nm[:,i] = normal_mode.real_to_normal_mode( map_rpmd.nucP[:,i] )

        #Update nuclear momentum by 1/2 a time-step
        if( map_rpmd.langevin == 'generalized' and (step == None or np.round(delt/self.delt, 9)) == 1.0 ):
            #lag 0 is the end point of the memory integral: trapezoid half-weight on delt*K(0). A full
            #weight removes too much of the (negative) K(0) = -gamma*omega_k from the friction and
            #overheats the internal modes, by tens of percent once omega_k*delt ~ 0.02
            self.nucP_nm *= (1.0 - delt * (self.gamma + 0.5 * self.delt * self.memK[:,0,None]) / (2 * map_rpmd.mass[None,:]))
            self.nucP_nm += 0.5 * delt * (self.Fdiss + self.Ffluc)
        self.nucP_nm += 0.5 * delt * self.d_nucP_nm

        #Update nuclear position by 1/2 a time-step
        tmp = nm_freq_prod[:,None] * map_rpmd.mass * self.nucR_nm
        self.nucR_nm[:] = (nm_freq_dif[:,None] * self.nucR_nm + 0.5 * delt / map_rpmd.mass * self.nucP_nm ) / nm_freq_sum[:,None]
        self.nucP_nm[:] = (-tmp + nm_freq_dif[:,None]*self.nucP_nm ) / nm_freq_sum[:,None]

        for i in range( map_rpmd.nnuc ):
            map_rpmd.nucR[:,i] = normal_mode.normal_mode_to_real( self.nucR_nm[:,i] )
            map_rpmd.nucP[:,i] = normal_mode.normal_mode_to_real( self.nucP_nm[:,i] )

        #Update electrons by full time-step
        R_bar = np.mean(map_rpmd.nucR, axis = 0); P_bar = np.mean(map_rpmd.nucP, axis = 0)
        map_rpmd.potential.calc_Hel( R_bar[None,:] ); map_rpmd.potential.calc_Hel_deriv( R_bar[None,:] )
        Hel_bar = map_rpmd.potential.Hel; d_Hel_bar = map_rpmd.potential.d_Hel
        V_bar = 0.5 * (Hel_bar[0,0,0] + Hel_bar[0,1,1])
        kappa = 0.5 * (Hel_bar[0,0,0] - Hel_bar[0,1,1])
        Delta = Hel_bar[0,0,1]
        Vz = np.sqrt( kappa**2 + np.abs(Delta)**2 )
        dkappa = 0.5 * (d_Hel_bar[0,:,0,0] - d_Hel_bar[0,:,1,1])
        dDelta = d_Hel_bar[0,:,0,1]
        NAC = 0.5 * ( Delta * dkappa - kappa * dDelta ) / ( kappa**2 + np.abs(Delta)**2 )
        d = (NAC * P_bar / map_rpmd.mass).sum()
        l = np.sqrt(Vz**2 + d**2)
        p = 0.5 * np.arctan2(d, Vz)
        U = np.exp(-1j*delt*V_bar) * np.array(
            [[np.cos(l*delt) - 1j*np.cos(2*p)*np.sin(l*delt), -np.sin(2*p)*np.sin(l*delt)],
             [np.sin(2*p)*np.sin(l*delt), np.cos(l*delt) + 1j*np.cos(2*p)*np.sin(l*delt)]])
        #U comes from the centroid and so is the same matrix for every bead - build a single
        #centroid-averaged coefficient vector and propagate it with one 2x2 matrix-vector product
        Sx_bar = np.mean(map_rpmd.mapSx); Sy_bar = np.mean(map_rpmd.mapSy); Sz_bar = np.mean(map_rpmd.mapSz)
        self.mapC[0] = np.abs(np.sqrt(np.maximum(0.5*(1 + Sz_bar), 0.0)))
        self.mapC[1] = np.exp(1j*np.arctan2(Sy_bar, Sx_bar))*np.abs(np.sqrt(np.maximum(0.5*(1 - Sz_bar), 0.0)))
        self.mapC[:] = U @ self.mapC
        SxSy = 2 * self.mapC[0].conj() * self.mapC[1]
        map_rpmd.mapSx[:] = SxSy.real
        map_rpmd.mapSy[:] = SxSy.imag
        map_rpmd.mapSz[:] = np.abs(self.mapC[0])**2 - np.abs(self.mapC[1])**2

        #mapSz is final at this point, so a trial step for the adaptive time-step routine can stop here
        if( probe ):
            return

        #Update nuclear position to full a time-step
        tmp = nm_freq_prod[:,None] * map_rpmd.mass * self.nucR_nm
        self.nucR_nm[:] = (nm_freq_dif[:,None] * self.nucR_nm + 0.5 * delt / map_rpmd.mass * self.nucP_nm ) / nm_freq_sum[:,None]
        self.nucP_nm[:] = (-tmp + nm_freq_dif[:,None]*self.nucP_nm ) / nm_freq_sum[:,None]
        for i in range( map_rpmd.nnuc ):
            map_rpmd.nucR[:,i] = normal_mode.normal_mode_to_real( self.nucR_nm[:,i] )
        map_rpmd.potential.calc_Hel( map_rpmd.nucR ); map_rpmd.potential.calc_Hel_deriv( map_rpmd.nucR )
        Hel = map_rpmd.potential.Hel; d_Hel = map_rpmd.potential.d_Hel
        map_rpmd.potential.Vbar = 0.5*(Hel[:,0,0] + Hel[:,1,1])
        map_rpmd.potential.Vz = np.sqrt(0.25*(Hel[:,0,0] - Hel[:,1,1])**2 + np.abs(Hel[:,0,1])**2)
        map_rpmd.potential.d_Vbar = 0.5*(d_Hel[:,:,0,0] + d_Hel[:,:,1,1])
        map_rpmd.potential.d_Vz = (0.25*(Hel[:,None,0,0] - Hel[:,None,1,1])*(d_Hel[:,:,0,0] - d_Hel[:,:,1,1]) + Hel[:,None,0,1]*d_Hel[:,:,0,1])/np.sqrt(0.25*(Hel[:,None,0,0] - Hel[:,None,1,1])**2 + np.abs(Hel[:,None,0,1])**2)
        #sz_sign overrides np.sign(mapSz) in the MASH delta-function force. spin_magnus_adaptive
        #uses it for the delt1 sub-step, which ends with mapSz sitting right on the crossing where
        #its own sign is meaningless
        if( sz_sign is None ):
            sz_sign = np.sign(map_rpmd.mapSz)[:,None]
        self.d_nucP = -map_rpmd.potential.d_Vbar
        self.d_nucP += -map_rpmd.potential.d_Vz * sz_sign
        for i in range( map_rpmd.nnuc ):
            self.d_nucP_nm[:,i] = normal_mode.real_to_normal_mode(self.d_nucP[:,i])

        #Update nuclear momentum to full time-step
        self.nucP_nm += 0.5 * delt * self.d_nucP_nm
        if( map_rpmd.langevin == 'generalized' and step != None):
            self.Fdiss = -1 / map_rpmd.mass[None,:] * np.sum(self.memK[:,None,1:] * self.memP[:,:,1:][:,:,::-1], axis=2) * self.delt
            self.Ffluc = self.Ffluci[:, (step+1) % (2*self.Nfluc)][:,None]
            self.nucP_nm += 0.5 * delt * (self.Fdiss + self.Ffluc)
            self.nucP_nm *= 1/(1.0 + delt * (self.gamma + 0.5 * self.delt * self.memK[:,0,None]) / (2 * map_rpmd.mass[None,:]))
            self.memP = np.roll( self.memP, -1, axis=2 ); self.memP[:,:,-1] = self.nucP_nm
        for i in range( map_rpmd.nnuc ):
            map_rpmd.nucP[:,i] = normal_mode.normal_mode_to_real( self.nucP_nm[:,i] )


    ###############################################################

    def spin_magnus_save( self, map_rpmd ):

        #Snapshot everything spin_magnus_step overwrites, so that the adaptive routine can restart
        #the step with a different time-step. Note d_nucP_nm is the force carried in from the
        #previous step and is overwritten in place at the end of spin_magnus_step, so it has to be
        #copied. potential.Hel/d_Hel and potential.Vbar/Vz/d_Vbar/d_Vz are recomputed from scratch
        #within every step and so do not need to be saved.
        #The generalized-Langevin buffers DO have to be saved. The trial full time-step that detects
        #a crossing runs its closing GLE block, which advances Ffluc to the next noise sample,
        #rebuilds Fdiss and rolls memP. Without rolling those back, every bisection probe would fire
        #its opening kick on different noise than the full step did, so the probe would not
        #reproduce the full step and the bisection can fail to bracket the crossing at all.
        gle = None
        if( map_rpmd.langevin == 'generalized' ):
            gle = ( np.copy( self.Fdiss ), np.copy( self.Ffluc ), np.copy( self.memP ) )

        return ( np.copy( map_rpmd.nucR ), np.copy( map_rpmd.nucP ), np.copy( map_rpmd.mapSx ),
                 np.copy( map_rpmd.mapSy ), np.copy( map_rpmd.mapSz ), np.copy( self.d_nucP_nm ),
                 gle )

    ###############################################################

    def spin_magnus_restore( self, map_rpmd, saved ):

        #Roll the system back to the state saved by spin_magnus_save
        nucR, nucP, mapSx, mapSy, mapSz, d_nucP_nm, gle = saved
        map_rpmd.nucR[:] = nucR
        map_rpmd.nucP[:] = nucP
        map_rpmd.mapSx = np.copy( mapSx )
        map_rpmd.mapSy = np.copy( mapSy )
        map_rpmd.mapSz = np.copy( mapSz )
        self.d_nucP_nm[:] = d_nucP_nm
        if( gle is not None ):
            #Rebind Fdiss/Ffluc rather than writing through them: the closing GLE block sets
            #self.Ffluc = self.Ffluci[:, k][:,None], which is a VIEW into the precomputed noise
            #series, so an in-place write here would permanently corrupt Ffluci. memP is always its
            #own array, so it is restored in place to avoid reallocating it on every probe.
            self.Fdiss = np.copy( gle[0] )
            self.Ffluc = np.copy( gle[1] )
            self.memP[:] = gle[2]

    ###############################################################

    def spin_magnus( self, map_rpmd, step ):

        #Spin-magnus integrator with a fixed time-step
        if( step == 0 ):
            self.spin_magnus_init( map_rpmd )

        self.spin_magnus_step( map_rpmd, self.delt, step )

    ###############################################################

    def spin_magnus_adaptive( self, map_rpmd, step ):

        #Spin-magnus integrator with an adaptive time-step. The nuclear force depends on
        #sign(mapSz), so a step in which mapSz crosses zero straddles a discontinuous force. When
        #that happens the step is thrown away and retaken as two sub-steps, delt1 landing on the
        #crossing itself and delt2 = delt - delt1 finishing the step. delt1 is located by
        #bisection on the mean of mapSz over the beads

        if( step == 0 ):
            self.spin_magnus_init( map_rpmd )
            self.spin_magnus_jit_setup( map_rpmd )

        #Compiled path (potential has a numba kernel, no Langevin): the same algorithm as below
        if( self.jit_args is not None ):
            self.spin_magnus_adaptive_jit( map_rpmd, step )
            return

        saved = self.spin_magnus_save( map_rpmd )
        Sz_0    = np.mean( map_rpmd.mapSz )
        mapSz_0 = np.copy( map_rpmd.mapSz )   #per-bead signs coming into the step

        #Try the full time-step first - most steps do not cross, so this costs nothing extra
        self.spin_magnus_step( map_rpmd, self.delt, step )

        if( np.sign( np.mean( map_rpmd.mapSz ) ) == np.sign( Sz_0 ) ):
            return

        #mapSz changed sign within the step. Bisect on [lo,hi] for the crossing time delt1, where lo
        #is the longest trial time-step that does not cross and hi the shortest one that does. The
        #full step above already established hi = delt, so the first trial is 0.5*delt
        lo = 0.0; hi = self.delt; delt1 = None
        for itr in range( SPIN_MAGNUS_MAX_ITER ):

            trial = 0.5 * ( lo + hi )
            self.spin_magnus_restore( map_rpmd, saved )
            self.spin_magnus_step( map_rpmd, trial, probe=True )
            Sz_trial = np.mean( map_rpmd.mapSz )

            if( np.abs( Sz_trial ) < SPIN_MAGNUS_SZ_TOL ):
                delt1 = trial
                break

            if( np.sign( Sz_trial ) != np.sign( Sz_0 ) ):
                hi = trial
            else:
                lo = trial

        if( delt1 is None ):
            print( 'ERROR: spin_magnus_adaptive failed to locate the mapSz sign change at step', step,
                   'within', SPIN_MAGNUS_MAX_ITER, 'bisections; |mean(mapSz)| =', np.abs( np.mean( map_rpmd.mapSz ) ),
                   'and bracket =', ( lo, hi ) )
            exit()

        #Retake the step as delt1 followed by delt2. Only one crossing is assumed to be possible
        #within a full time-step, so the second sub-step is not checked
        self.spin_magnus_restore( map_rpmd, saved )

        #Full delt1 sub-step. mapSz lands on the crossing, where its own sign is meaningless, so pin
        #the end-of-step force to the surface the step came in on. That leaves nucP fully updated to
        #t+delt1 before the rescaling check below reads it
        self.spin_magnus_step( map_rpmd, delt1, step=None, sz_sign=np.sign(mapSz_0)[:,None] )

        ### START HERE AI!!! Momentum Rescaling
        Vz = map_rpmd.potential.Vz #already evaluated at the delt1 geometry by spin_magnus_step
        Vz_bar = np.average(Vz)

        R_bar = np.mean(map_rpmd.nucR, axis = 0); P_bar = np.mean(map_rpmd.nucP, axis = 0)
        map_rpmd.potential.calc_Hel( R_bar[None,:] ); map_rpmd.potential.calc_Hel_deriv( R_bar[None,:] )
        Hel_bar = map_rpmd.potential.Hel; d_Hel_bar = map_rpmd.potential.d_Hel
        kappa = 0.5 * (Hel_bar[0,0,0] - Hel_bar[0,1,1])
        Delta = Hel_bar[0,0,1]
        dkappa = 0.5 * (d_Hel_bar[0,:,0,0] - d_Hel_bar[0,:,1,1])
        dDelta = d_Hel_bar[0,:,0,1]
        NAC = 0.5 * ( Delta * dkappa - kappa * dDelta ) / ( kappa**2 + np.abs(Delta)**2 )

        Pmw_bar = P_bar / np.sqrt(map_rpmd.mass)
        NACmw = NAC / np.sqrt(map_rpmd.mass)
        unit_NACmw = NACmw / np.sqrt(np.sum( NACmw**2 ))
        Pmw_i = np.sum(Pmw_bar * unit_NACmw)

        KE_i = 0.5*Pmw_i**2

        if ( Sz_0 > 0 or KE_i > 2*Vz_bar ):
            # The hopping happens: transferring to a lower state or the kenitic energy is sufficient
            # reach the point of a potential surface hopping. The momentum rescaling is about to be performed
            KE_f = KE_i + 2 * Vz_bar * np.sign(Sz_0)
            Pmw_f = np.sign(Pmw_i) * np.sqrt(2 * KE_f)
            map_rpmd.nucP += np.sqrt(map_rpmd.mass) * (Pmw_f - Pmw_i) * unit_NACmw
            self.d_nucP += 2 * map_rpmd.potential.d_Vz * np.sign(mapSz_0)[:,None]
        else:
            # The hopping is frustrated, momenta will be bounced back on the direction of NAC
            map_rpmd.nucP += -2 * np.sqrt(map_rpmd.mass) * Pmw_i * unit_NACmw
        ### STOP HERE AI!!! Momentum Rescaling

        #d_nucP is carried across the sub-step boundary and drives the opening half-kick of delt2, so
        #rebuild it on the surface the hop check settled on. Vbar/Vz/d_Vbar/d_Vz are still the
        #delt1-geometry arrays - the centroid calc_Hel above only rebinds potential.Hel/d_Hel - so
        #this costs no new potential evaluation
        #self.d_nucP = -map_rpmd.potential.d_Vbar
        #self.d_nucP += -map_rpmd.potential.d_Vz * np.sign(mapSz_next)[:,None]
        for i in range( map_rpmd.nnuc ):
            self.d_nucP_nm[:,i] = normal_mode.real_to_normal_mode(self.d_nucP[:,i])

        #Now propagate for second half
        self.spin_magnus_step( map_rpmd, self.delt - delt1, step )

    ###############################################################

    def spin_magnus_jit_setup( self, map_rpmd ):

        #Decide once, at step 0, whether spin_magnus_adaptive runs compiled (_magnus_adaptive). That
        #needs a potential with a numba kernel (potential.jit_id != 0) and either no thermostat or the
        #generalized Langevin one; anything else (stochastic Langevin) keeps the numpy path above.
        #RPMASH_NOJIT=1 forces the numpy path (A/B checks).
        #Everything the compiled step needs is packed into jit_args here, so the per-step call
        #does no setup. The normal-mode FFT becomes a product with the orthogonal matrix T built
        #from real_to_normal_mode (identically [[1.0]] for one bead).
        self.jit_args = None
        pot = map_rpmd.potential
        if( getattr( pot, 'jit_id', 0 ) == 0 or map_rpmd.langevin not in ( None, 'generalized' )
            or os.environ.get( 'RPMASH_NOJIT', '0' ) not in ( '', '0' ) ):
            return

        nbds, nnuc = map_rpmd.nbds, map_rpmd.nnuc
        T = np.zeros( [nbds, nbds] )
        for i in range( nbds ):
            T[:,i] = normal_mode.real_to_normal_mode( np.eye( nbds )[i] )

        #the compiled step writes these arrays in place, so they must be contiguous float64
        map_rpmd.nucR = np.ascontiguousarray( map_rpmd.nucR, dtype=np.float64 )
        map_rpmd.nucP = np.ascontiguousarray( map_rpmd.nucP, dtype=np.float64 )
        self.d_nucP    = np.ascontiguousarray( self.d_nucP, dtype=np.float64 )
        self.d_nucP_nm = np.ascontiguousarray( self.d_nucP_nm, dtype=np.float64 )

        self.jit_args = ( np.zeros( nbds ), np.zeros( [nbds, nnuc] ),                  #Vz, d_Vz
                          np.ascontiguousarray( self.nm_freq, dtype=np.float64 ),
                          T, np.ascontiguousarray( T.T ),
                          np.ascontiguousarray( np.ravel( map_rpmd.mass ), dtype=np.float64 ),
                          pot.jit_id, pot.jit_params(),
                          np.zeros( [nbds, 2, 2] ), np.zeros( [nbds, nnuc, 2, 2] ),   #Hel, d_Hel
                          np.zeros( [1, 2, 2] ), np.zeros( [1, nnuc, 2, 2] ),         #centroid Hel, d_Hel
                          np.zeros( [1, nnuc] ),                                       #centroid nucR
                          np.zeros( 2 ) )                                              #bisection bracket

        #Generalized Langevin state, updated in place by the compiled step: memP, Fdiss and Ffluc are
        #rebound to contiguous copies (numpy may hold Ffluc as a view into Ffluci) so that self.memP
        #etc. keep reflecting the running state, e.g. for the restart bank written by therm.py.
        #Without a thermostat, 1-element placeholders keep a single compiled signature.
        if( map_rpmd.langevin == 'generalized' ):
            self.memP   = np.ascontiguousarray( self.memP, dtype=np.float64 ).copy()
            self.Fdiss  = np.ascontiguousarray( self.Fdiss, dtype=np.float64 ).copy()
            self.Ffluc  = np.ascontiguousarray( self.Ffluc, dtype=np.float64 ).copy()
            self.Ffluci = np.ascontiguousarray( self.Ffluci, dtype=np.float64 )
            self.gle_args = ( True, float( self.gamma ), float( self.delt ),
                              np.ascontiguousarray( self.memK, dtype=np.float64 ),
                              self.memP, self.Ffluci, self.Fdiss, self.Ffluc )
        else:
            self.gle_args = ( False, 0.0, float( self.delt ), np.zeros( [nbds, 1] ),
                              np.zeros( [nbds, nnuc, 1] ), np.zeros( [nbds, 1] ),
                              np.zeros( [nbds, nnuc] ), np.zeros( [nbds, nnuc] ) )

    ###############################################################

    def spin_magnus_adaptive_jit( self, map_rpmd, step ):

        #One compiled spin_magnus_adaptive step; same algorithm, same error exit
        rc = _magnus_adaptive( self.delt, SPIN_MAGNUS_SZ_TOL, SPIN_MAGNUS_MAX_ITER,
                               map_rpmd.nucR, map_rpmd.nucP, map_rpmd.mapSx, map_rpmd.mapSy, map_rpmd.mapSz,
                               self.d_nucP, self.d_nucP_nm, *self.jit_args, step, *self.gle_args )
        if( rc < 0 ):
            lo, hi = self.jit_args[-1]
            print( 'ERROR: spin_magnus_adaptive failed to locate the mapSz sign change at step', step,
                   'within', SPIN_MAGNUS_MAX_ITER, 'bisections; |mean(mapSz)| =', np.abs( np.mean( map_rpmd.mapSz ) ),
                   'and bracket =', ( lo, hi ) )
            exit()

    ###############################################################

    def update_vv_nucP( self, map_rpmd ):

        #Update nuclear momentum by 1/2 a time-step
        map_rpmd.nucP += 0.5 * self.delt * self.d_nucP_for_vv

    ###############################################################

    def update_vv_nucR( self, map_rpmd ):

        #Update nuclear position by a full time-step
        map_rpmd.nucR += map_rpmd.nucP * self.delt / map_rpmd.mass

    ###############################################################

    def update_analyt_nucR( self, map_rpmd ):

        #Update nuclear position by a full time-step using analytical
        #result for internal modes of ring-polymer

        #Transform position and velocities to normal-modes using fourier-transform
        #Note this is faster than directly diagonalizing the frequency matrix
        nucR_nm = np.zeros([map_rpmd.nbds, map_rpmd.nnuc])
        nucV_nm = np.zeros([map_rpmd.nbds, map_rpmd.nnuc])
        for i in range( map_rpmd.nnuc ):
            nucR_nm[:,i] = normal_mode.real_to_normal_mode( map_rpmd.nucR[:,i] )
            nucV_nm[:,i] = normal_mode.real_to_normal_mode( map_rpmd.nucP[:,i] / map_rpmd.mass[i] )

        #Evolve position of the zero-freq mode using velocity-verlet
        #this is the force on the centroid and accounts for the external force on the position
        #external force on momentum accounted for in update_nucP call of velocity-verlet algorithm
        nucR_nm[0,:] += nucV_nm[0,:] * self.delt

        #evolve position/velocities of all other modes using analytical result for hamonic oscillators
        #Note that all nuclei have same nm frequency
        c1 = np.copy( nucV_nm[1:,:] / self.nm_freq[1:,None] )
        c2 = np.copy( nucR_nm[1:,:] )
        freq_dt = self.nm_freq[1:] * self.delt

        nucR_nm[1:,:] = c1 * np.sin( freq_dt )[:,None] + c2 * np.cos( freq_dt )[:,None]

        nucV_nm[1:,:] = self.nm_freq[1:,None] * ( c1 * np.cos( freq_dt )[:,None] - c2 * np.sin( freq_dt )[:,None] )

        #Inverse transform back to real space and convert velocity back to momentum
        for i in range( map_rpmd.nnuc ):
            map_rpmd.nucR[:,i] = normal_mode.normal_mode_to_real( nucR_nm[:,i] )
            map_rpmd.nucP[:,i] = map_rpmd.mass[i] * normal_mode.normal_mode_to_real( nucV_nm[:,i] )

    ###############################################################

    def update_cayley_nucR( self, map_rpmd ):

        #Update nuclear position by a full time-step using Cayley integration scheme
        #See Korol, Bou-Rabee and Miller III JCP 2019

        #Transform position and velocities to normal-modes using fourier-transform
        #Note this is faster than directly diagonalizing the frequency matrix
        nucR_nm = np.zeros([map_rpmd.nbds, map_rpmd.nnuc])
        nucV_nm = np.zeros([map_rpmd.nbds, map_rpmd.nnuc])
        for i in range( map_rpmd.nnuc ):
            nucR_nm[:,i] = normal_mode.real_to_normal_mode( map_rpmd.nucR[:,i] )
            nucV_nm[:,i] = normal_mode.real_to_normal_mode( map_rpmd.nucP[:,i] / map_rpmd.mass[i] )

        #evolve position/velocity of all modes using cayley transform
        nucR_nm_copy = np.copy( nucR_nm )
        nucV_nm_copy = np.copy( nucV_nm )

        nucR_nm = ( self.nm_freq_dif[:,None] * nucR_nm_copy + self.delt * nucV_nm_copy ) / self.nm_freq_sum[:,None]

        nucV_nm = ( -self.nm_freq_prod[:,None] * nucR_nm_copy + self.nm_freq_dif[:,None] * nucV_nm_copy ) / self.nm_freq_sum[:,None]

        #Inverse transform back to real space and convert velocity back to momentum
        for i in range( map_rpmd.nnuc ):
            map_rpmd.nucR[:,i] = normal_mode.normal_mode_to_real( nucR_nm[:,i] )
            map_rpmd.nucP[:,i] = map_rpmd.mass[i] * normal_mode.normal_mode_to_real( nucV_nm[:,i] )

    ###############################################################

    def update_vv_mapRP( self, map_rpmd ):

        #Internal velocity-verlet algorithm for mapping variables
        #Run for small_dt_ratio number of steps for each nuclear update

        small_dt = self.delt / self.small_dt_ratio
        for _ in range( self.small_dt_ratio ):

            #Calculate first time derivative of mapping momentum
            d_mapP = map_rpmd.get_timederiv_mapP()
            
            #Update mapping momentum by 1/4 a time-step
            self.update_vv_mapP( map_rpmd, d_mapP, small_dt )

            #Calculate the time derivative of the mapping position accordingly
            d_mapR = map_rpmd.get_timederiv_mapR()

            #Update mapping position by 1/2 a time-step
            self.update_vv_mapR( map_rpmd, d_mapR, small_dt )

            #Update first time derivative of mapping position at new 1/2 time-step
            d_mapP = map_rpmd.get_timederiv_mapP()

            #Update mapping momentum to another 1/4 time-step to reach 1/2 a time-step
            self.update_vv_mapP( map_rpmd, d_mapP, small_dt )

    ###############################################################

    def update_vv_mapP( self, map_rpmd, d_mapP, small_dt ):

        #Update mapping momentum by 1/4 a time-step
        map_rpmd.mapP += 0.25 * small_dt * d_mapP

    ###############################################################

    def update_vv_mapR( self, map_rpmd, d_mapR, small_dt ):

        #Update mapping position by 1/2 a time-step
        map_rpmd.mapR += 0.5 * d_mapR * small_dt

    ###############################################################
    
    def update_vv_mapSyz( self, map_rpmd, d_mapSy, d_mapSz, small_dt ):

        #Update spin-yz by a 1/4 a time-step
        mapSz_0 = np.copy(map_rpmd.mapSz)
        map_rpmd.mapSy += 0.25 * d_mapSy * small_dt
        map_rpmd.mapSz += 0.25 * d_mapSz * small_dt

        if ( np.array_equal( np.sign(mapSz_0), np.sign(map_rpmd.mapSz)) == False ):
            #if there is a different sign of Sz before and after the step
            H_bo = map_rpmd.potential.get_bopes(map_rpmd.nucR)
            Vz = (H_bo[:,1]-H_bo[:,0])/2
            if ( map_rpmd.centroid_bool==False):
                #if the centroid approximation is not applied, rescale the whole phase space made of ring polymers
                NAC = map_rpmd.potential.calc_NAC(map_rpmd.nucR)

            else:
                #if the centroid approximation is applied, all beads are non-adiabatically coupled with the same NAC vectors
                #which are determined by the centroid of ring polymers
                R_bar = np.mean(map_rpmd.nucR, axis = 0)
                Rbar_arr = np.tile(R_bar, (map_rpmd.nbds, 1))
                NAC = map_rpmd.potential.calc_NAC(Rbar_arr)

            unit_NAC = NAC / np.sqrt(np.sum( NAC**2 ))

            nucP_NAC = np.sum(map_rpmd.nucP * unit_NAC) # the nuclear momentum norm along the NAC direction
            KE_eff = nucP_NAC**2 * np.sum(unit_NAC**2 / map_rpmd.mass[np.newaxis,:]) / 2 # the effective kinetic energy along the NAC direction

            if ( mapSz_0[0] > 0 or KE_eff > 2 * np.sum(Vz) ):
                # The hopping happens: transferring to a lower state or the kenitic energy is sufficient
                # reach the point of a potential surface hopping. The momentum rescaling is about to be performed
                # KE_eff += 2 * Vz * np.sign( Sz,init )

                nucP2_NAC_new = nucP_NAC**2 + 2*np.sum(Vz*np.sign(mapSz_0)) / np.sum(unit_NAC**2 / map_rpmd.mass[np.newaxis,:] / 2) 
                nucP_NAC_new = np.sign(nucP_NAC) * np.sqrt(nucP2_NAC_new)
                map_rpmd.nucP += (nucP_NAC_new - nucP_NAC) * unit_NAC

            else:
                # The hopping is frustrated, momenta will be bounced back on the direction of NAC
                # Sz will be inverse
                map_rpmd.nucP -= 2*nucP_NAC * unit_NAC
                #map_rpmd.mapSz *= -1


#        if ( np.array_equal( np.sign(mapSz_0), np.sign(map_rpmd.mapSz)) == False ):
#            print("DO SOMETHING!!!")
#            print(mapSz_0)
#            print(map_rpmd.mapSz)
#            #if there is a different sign of Sz before and after the step
#            if ( map_rpmd.centroid_bool==False):
#                #if the centroid approximation is not applied, rescale the whole phase space made of ring polymers
#                H_bo = map_rpmd.potential.get_bopes(map_rpmd.nucR)
#                Vz = (H_bo[:,1]-H_bo[:,0])/2
#                NACmw = map_rpmd.potential.calc_NAC(map_rpmd.nucR) / np.sqrt(map_rpmd.mass[np.newaxis,:])
#
#            else:
#                #if the centroid approximation is applied, all beads are non-adiabatically coupled with the same NAC vectors
#                #which are determined by the centroid of ring polymers
#                R_bar = np.mean(map_rpmd.nucR, axis = 0)
#                Rbar_arr = np.tile(R_bar, (map_rpmd.nbds, 1))
#                H_bo = map_rpmd.potential.get_bopes(Rbar_arr)
#                Vz = (H_bo[:,1]-H_bo[:,0])/2
#                NAC = map_rpmd.potential.calc_NAC(Rbar_arr)
#
#            unit_NACmw = NACmw / np.sqrt(np.sum( NACmw**2 ))
#
#            nucPmw_NACmw = np.sum(map_rpmd.nucP / np.sqrt(map_rpmd.mass[np.newaxis,:]) * unit_NACmw) # the nuclear momentum norm along the NAC direction
#            KE_eff = nucPmw_NACmw**2 / 2 # the effective kinetic energy along the NAC direction
#
#            if ( mapSz_0[0] > 0 or KE_eff > 2 * np.sum(Vz) ):
#                # The hopping happens: transferring to a lower state or the kenitic energy is sufficient
#                # reach the point of a potential surface hopping. The momentum rescaling is about to be performed
#                # KE_eff += 2 * Vz * np.sign( Sz,init )
#
#                print("Rescale!")
#                nucPmw2_NACmw_new = nucPmw_NACmw**2 + 4*np.sum(Vz*np.sign(mapSz_0)) 
#                nucPmw_NACmw_new = np.sign(nucPmw_NACmw) * np.sqrt(nucPmw2_NACmw_new)
#                map_rpmd.nucP += (nucPmw_NACmw_new - nucPmw_NACmw) * np.sqrt(map_rpmd.mass[np.newaxis,:]) * unit_NACmw
#
#            else:
#                # The hopping is frustrated, momenta will be bounced back on the direction of NAC
#                # Sz will be inverse
#                print("Reverse!")
#                map_rpmd.nucP -= 2 * nucPmw_NACmw * np.sqrt(map_rpmd.mass[np.newaxis,:]) * unit_NACmw
#                map_rpmd.mapSz *= -1
#


                '''for i in range(map_rpmd.nbds):
                    if (np.sign(mapSz_0[i])!=np.sign(map_rpmd.mapSz[i])):

                        unit_NAC = NAC[i] / np.sqrt(np.sum( NAC[i]**2 ))

                        nucP_NAC = np.sum(map_rpmd.nucP[i] * unit_NAC) # the nuclear momentum norm along the NAC direction
                        KE_eff = nucP_NAC**2 * np.sum(unit_NAC**2 / map_rpmd.mass) / 2 # the effective kinetic energy along the NAC direction

                        if ( mapSz_0[i] > 0 or KE_eff > 2 * Vz[i] ):
                            # The hopping happens: transferring to a lower state or the kenitic energy is sufficient
                            # reach the point of a potential surface hopping. The momentum rescaling is about to be performed
                            # KE_eff += 2 * Vz * np.sign( Sz,init )

                            nucP2_NAC_new = nucP_NAC**2 + 2*Vz[i]*np.sign(mapSz_0[i]) / np.sum(unit_NAC**2 / map_rpmd.mass / 2) 
                            nucP_NAC_new = np.sign(nucP_NAC) * np.sqrt(nucP2_NAC_new)
                            map_rpmd.nucP[i] += (nucP_NAC_new - nucP_NAC) * unit_NAC

                        else:
                            # The hopping is frustrated, momenta will be bounced back on the direction of NAC
                            # Sz will be inverse
                            map_rpmd.nucP[i] -= 2*nucP_NAC * unit_NAC
                            map_rpmd.mapSz[i] *= -1
        
            else:
                #if there is a different sign of Sz before and after the step
                R_bar = np.mean(map_rpmd.nucR, axis = 0)
                Rbar_arr = np.tile(R_bar, (map_rpmd.nbds, 1))
                Vz = map_rpmd.potential.get_bopes(Rbar_arr)[0, 1]
                NAC = map_rpmd.potential.calc_NAC(Rbar_arr)[0]

                unit_NAC = NAC / np.sqrt(np.sum( NAC**2 ))

                P_bar = np.mean(map_rpmd.nucP, axis = 0)

                nucP_NAC = np.sum(P_bar * unit_NAC) # the nuclear momentum norm along the NAC direction
                KE_eff = nucP_NAC**2 * np.sum(unit_NAC**2 / map_rpmd.mass) / 2 # the effective kinetic energy along the NAC direction

                if ( mapSz_0[0] > 0 or KE_eff > 2 * Vz ):
                    # The hopping happens: transferring to a lower state or the kenitic energy is sufficient
                    # reach the point of a potential surface hopping. The momentum rescaling is about to be performed
                    # KE_eff += 2 * Vz * np.sign( Sz,init )

                    nucP2_NAC_new = nucP_NAC**2 + 2*Vz*np.sign(mapSz_0[0]) / np.sum(unit_NAC**2 / map_rpmd.mass / 2)
                    nucP_NAC_new = np.sign(nucP_NAC) * np.sqrt(nucP2_NAC_new)
                    map_rpmd.nucP += (nucP_NAC_new - nucP_NAC) * unit_NAC[np.newaxis,:]

                else:
                    # The hopping is frustrated, momenta will be bounced back on the direction of NAC
                    # Sz will be inverse
                    map_rpmd.nucP -= 2*nucP_NAC * unit_NAC[np.newaxis,:]
                    map_rpmd.mapSz *= -1'''

    ###############################################################

    def update_vv_mapSx( self, map_rpmd, d_mapSx, small_dt):

        #Update spin-x by 1/2 a time-step
        map_rpmd.mapSx += 0.5 * d_mapSx * small_dt

    ###############################################################
    def update_vv_mapS(self, map_rpmd):
        #Internal velocity-verlet algorithm for spin mapping variables
        #Run for small_dt_ratio number of steps for each nuclear update

        small_dt = self.delt / self.small_dt_ratio
        for _ in range( self.small_dt_ratio ):

            #Calculate first time derivative of mapping 'momentum' - mapping Sy and Sz
            d_mapSy, d_mapSz = map_rpmd.get_timederiv_mapSyz()

            #Update mapping 'momentum' by 1/4 a time-step
            self.update_vv_mapSyz( map_rpmd, d_mapSy, d_mapSz, small_dt )

            #Calculate the time derivative of mapSx accordingly
            d_mapSx = map_rpmd.get_timederiv_mapSx()

            #Update mapping 'position' by 1/2 a time-step
            self.update_vv_mapSx( map_rpmd, d_mapSx, small_dt )

            #Update first time derivative of mapping 'momentum' at new 1/2 time-step and make it to a full 1/2 time-step
            d_mapSy, d_mapSz = map_rpmd.get_timederiv_mapSyz()
            self.update_vv_mapSyz( map_rpmd, d_mapSy, d_mapSz, small_dt )

    ###############################################################

    def abm( self, map_rpmd, step ):

        #Integrates the equations of motion using a 4th order Adams-Bashforth-Moulton Predictor-Corrector integrator
        #Following equations in https://en.wikipedia.org/wiki/Linear_multistep_method
        #Predictor step is the Adams-Bashforth method for Y_n+4 to get current time derivative
        #Corrector step is the Adams-Moulton method for Y_n+3 with f(t_n+3, Y_n+3) as the result from the Predictor step

        if step < 4:
            #use rk4 integration for the first 4 steps to obtain an initial set of previous derivative values
            #store current state of system
            prev_nucR = np.copy( map_rpmd.nucR )
            prev_nucP = np.copy( map_rpmd.nucP )
            prev_mapR = np.copy( map_rpmd.mapR )
            prev_mapP = np.copy( map_rpmd.mapP )

            #propagate by a single timestep using rk4
            self.rk4( map_rpmd )

            #calculate derivative over last time step and store in previous arrays
            self.prev_d_nucR[step] = ( map_rpmd.nucR - prev_nucR ) / self.delt
            self.prev_d_nucP[step] = ( map_rpmd.nucP - prev_nucP ) / self.delt
            self.prev_d_mapR[step] = ( map_rpmd.mapR - prev_mapR ) / self.delt
            self.prev_d_mapP[step] = ( map_rpmd.mapP - prev_mapP ) / self.delt

        else:
            #Use the previous 4 derivatives to calculate the current derivative
            #store current state of system
            prev_nucR = np.copy( map_rpmd.nucR )
            prev_nucP = np.copy( map_rpmd.nucP )
            prev_mapR = np.copy( map_rpmd.mapR )
            prev_mapP = np.copy( map_rpmd.mapP )

            #Predictor step propagation
            map_rpmd.nucR = prev_nucR + ( self.prev_d_nucR[3]*55 - self.prev_d_nucR[2]*59 + self.prev_d_nucR[1]*37 - self.prev_d_nucR[0]*9 ) * self.delt / 24
            map_rpmd.nucP = prev_nucP + ( self.prev_d_nucP[3]*55 - self.prev_d_nucP[2]*59 + self.prev_d_nucP[1]*37 - self.prev_d_nucP[0]*9 ) * self.delt / 24
            map_rpmd.mapR = prev_mapR + ( self.prev_d_mapR[3]*55 - self.prev_d_mapR[2]*59 + self.prev_d_mapR[1]*37 - self.prev_d_mapR[0]*9 ) * self.delt / 24
            map_rpmd.mapP = prev_mapP + ( self.prev_d_mapP[3]*55 - self.prev_d_mapP[2]*59 + self.prev_d_mapP[1]*37 - self.prev_d_mapP[0]*9 ) * self.delt / 24

            #Shift back previous derivatives
            self.prev_d_nucR[:-1] = self.prev_d_nucR[1:]
            self.prev_d_nucP[:-1] = self.prev_d_nucP[1:]
            self.prev_d_mapR[:-1] = self.prev_d_mapR[1:]
            self.prev_d_mapP[:-1] = self.prev_d_mapP[1:]

            #Calculate and store new current derivatives for corrector step
            self.prev_d_nucR[3], self.prev_d_nucP[3], self.prev_d_mapR[3], self.prev_d_mapP[3] = map_rpmd.get_timederivs()

            #Corrector step propagation
            map_rpmd.nucR = prev_nucR + ( self.prev_d_nucR[3]*9 + self.prev_d_nucR[2]*19 - self.prev_d_nucR[1]*5 + self.prev_d_nucR[0]*1 ) * self.delt / 24
            map_rpmd.nucP = prev_nucP + ( self.prev_d_nucP[3]*9 + self.prev_d_nucP[2]*19 - self.prev_d_nucP[1]*5 + self.prev_d_nucP[0]*1 ) * self.delt / 24
            map_rpmd.mapR = prev_mapR + ( self.prev_d_mapR[3]*9 + self.prev_d_mapR[2]*19 - self.prev_d_mapR[1]*5 + self.prev_d_mapR[0]*1 ) * self.delt / 24
            map_rpmd.mapP = prev_mapP + ( self.prev_d_mapP[3]*9 + self.prev_d_mapP[2]*19 - self.prev_d_mapP[1]*5 + self.prev_d_mapP[0]*1 ) * self.delt / 24

            #Calculate and store new (updated) current derivatives for next timestep
            self.prev_d_nucR[3], self.prev_d_nucP[3], self.prev_d_mapR[3], self.prev_d_mapP[3] = map_rpmd.get_timederivs()

    ###############################################################

    def error_check( self, map_rpmd ):

        if( self.intype not in ['vv', 'analyt', 'cayley', 'rk4', 'abm', 'spin_magnus', 'spin_magnus_adaptive'] ):
            print("ERROR: intype not one of valid types: 'vv', 'analyt', 'cayley', 'rk4', 'abm', 'spin_magnus', 'spin_magnus_adaptive'")
            exit()

        if( self.intype in ['vv', 'analyt', 'cayley' ] and map_rpmd.methodname in ['MV-RPMD', 'mod-MV-RPMD'] ):
            print("ERROR: Cannot run", map_rpmd.methodname,"with velocity-verlet based integrator", self.intype)
            exit()

    ###############################################################

###############################################################
#                COMPILED SPIN-MAGNUS (numba)                 #
###############################################################
#Line-by-line translations of spin_magnus_step and spin_magnus_adaptive (langevin None or 'generalized'), used by
#spin_magnus_adaptive_jit when the potential has a compiled kernel (potential.jit_hel_kernel).
#Every array argument is updated in place. Expressions keep the numpy versions' operation order;
#the remaining differences are the last bits of the transcendental functions (numba/LLVM vs numpy).

@njit( cache=True )
def _nm_apply( M, x, out ):

    #out = M @ x for x (nbds, nnuc): the normal-mode transform as a product with the orthogonal
    #matrix T (or its transpose for the inverse). Exactly out = x for one bead (M = [[1.0]])
    nb, nn = x.shape
    for k in range( nb ):
        for j in range( nn ):
            acc = M[k,0] * x[0,j]
            for i in range( 1, nb ):
                acc += M[k,i] * x[i,j]
            out[k,j] = acc

@njit( cache=True )
def _mean1( x ):

    #np.mean of a 1d bead array
    s = x[0]
    for i in range( 1, x.shape[0] ):
        s += x[i]
    return s / x.shape[0]

@njit( cache=True )
def _mean0( x, out ):

    #np.mean( x, axis=0 ) for x (nbds, nnuc): the centroid
    nb, nn = x.shape
    for j in range( nn ):
        s = x[0,j]
        for i in range( 1, nb ):
            s += x[i,j]
        out[j] = s / nb

@njit( cache=True )
def _magnus_step( delt, probe, pin_sign, sz_sign,
                  nucR, nucP, mapSx, mapSy, mapSz, d_nucP, d_nucP_nm,
                  Vz, d_Vz, nm_freq, T, Tt, mass, jit_id, prm, Hel, d_Hel, Hc, dHc, Rc,
                  has_step, step, gle, gamma, delt_ref, memK, memP, Ffluci, Fdiss, Ffluc ):

    #Compiled spin_magnus_step (langevin None or 'generalized'). probe: return once mapS is updated. pin_sign: use
    #sz_sign (per bead) instead of sign(mapSz) in the end-of-step MASH force. Also leaves Vz, d_Vz
    #and d_nucP at the end-of-step geometry, as the numpy version does on the potential/integrator.
    nb, nn = nucR.shape
    nR = np.empty( (nb, nn) ); nP = np.empty( (nb, nn) )
    _nm_apply( T, nucR, nR ); _nm_apply( T, nucP, nP )

    #Generalized-Langevin opening half-kick. As in spin_magnus_step it fires on full steps and on
    #every call without a step index (bisection probes and the delt1 sub-step), not on delt2
    if( gle and ( not has_step or np.abs( delt / delt_ref - 1.0 ) < 5e-10 ) ):
        for k in range( nb ):
            for j in range( nn ):
                nP[k,j] *= ( 1.0 - delt * ( gamma + 0.5 * delt_ref * memK[k,0] ) / ( 2 * mass[j] ) )
                nP[k,j] += 0.5 * delt * ( Fdiss[k,j] + Ffluc[k,j] )
    #Update nuclear momentum and position by 1/2 a time-step (cayley)
    for k in range( nb ):
        prod = 0.5 * delt * nm_freq[k]**2
        fsum = 1 + 0.125 * delt * prod
        fdif = 1 - 0.125 * delt * prod
        for j in range( nn ):
            nP[k,j] += 0.5 * delt * d_nucP_nm[k,j]
            tmp = prod * mass[j] * nR[k,j]
            r = ( fdif * nR[k,j] + 0.5 * delt / mass[j] * nP[k,j] ) / fsum
            p = ( -tmp + fdif * nP[k,j] ) / fsum
            nR[k,j] = r; nP[k,j] = p
    _nm_apply( Tt, nR, nucR ); _nm_apply( Tt, nP, nucP )

    #Update electrons by full time-step, with the propagator built at the centroid
    Pc = np.empty( nn )
    _mean0( nucR, Rc[0] ); _mean0( nucP, Pc )
    jit_hel_kernel( jit_id, Rc, prm, Hc, dHc )
    V_bar = 0.5 * ( Hc[0,0,0] + Hc[0,1,1] )
    kappa = 0.5 * ( Hc[0,0,0] - Hc[0,1,1] )
    Delta = Hc[0,0,1]
    Vzc = np.sqrt( kappa**2 + np.abs( Delta )**2 )
    d = 0.0
    for j in range( nn ):
        dkappa = 0.5 * ( dHc[0,j,0,0] - dHc[0,j,1,1] )
        dDelta = dHc[0,j,0,1]
        NAC = 0.5 * ( Delta * dkappa - kappa * dDelta ) / ( kappa**2 + np.abs( Delta )**2 )
        term = NAC * Pc[j] / mass[j]
        d = term if j == 0 else d + term
    l = np.sqrt( Vzc**2 + d**2 )
    p = 0.5 * np.arctan2( d, Vzc )
    ph  = np.exp( -1j * delt * V_bar )
    U00 = ph * ( np.cos(l*delt) - 1j*np.cos(2*p)*np.sin(l*delt) )
    U01 = ph * complex( -np.sin(2*p)*np.sin(l*delt), 0.0 )
    U10 = ph * complex( np.sin(2*p)*np.sin(l*delt), 0.0 )
    U11 = ph * ( np.cos(l*delt) + 1j*np.cos(2*p)*np.sin(l*delt) )

    Sx_bar = _mean1( mapSx ); Sy_bar = _mean1( mapSy ); Sz_bar = _mean1( mapSz )
    C0 = complex( np.abs( np.sqrt( max( 0.5*(1 + Sz_bar), 0.0 ) ) ), 0.0 )
    C1 = np.exp( 1j*np.arctan2( Sy_bar, Sx_bar ) ) * complex( np.abs( np.sqrt( max( 0.5*(1 - Sz_bar), 0.0 ) ) ), 0.0 )
    D0 = U00 * C0 + U01 * C1
    D1 = U10 * C0 + U11 * C1
    SxSy = 2 * np.conj( D0 ) * D1
    Sz_new = np.abs( D0 )**2 - np.abs( D1 )**2
    for k in range( nb ):
        mapSx[k] = SxSy.real
        mapSy[k] = SxSy.imag
        mapSz[k] = Sz_new

    #mapSz is final at this point, so a trial step for the adaptive time-step routine can stop here
    if( probe ):
        return

    #Update nuclear position to full a time-step
    for k in range( nb ):
        prod = 0.5 * delt * nm_freq[k]**2
        fsum = 1 + 0.125 * delt * prod
        fdif = 1 - 0.125 * delt * prod
        for j in range( nn ):
            tmp = prod * mass[j] * nR[k,j]
            r = ( fdif * nR[k,j] + 0.5 * delt / mass[j] * nP[k,j] ) / fsum
            p2 = ( -tmp + fdif * nP[k,j] ) / fsum
            nR[k,j] = r; nP[k,j] = p2
    _nm_apply( Tt, nR, nucR )

    #MASH force at the new geometry
    jit_hel_kernel( jit_id, nucR, prm, Hel, d_Hel )
    for k in range( nb ):
        H00 = Hel[k,0,0]; H11 = Hel[k,1,1]; H01 = Hel[k,0,1]
        Vz[k] = np.sqrt( 0.25*(H00 - H11)**2 + np.abs( H01 )**2 )
        sgn = sz_sign[k] if pin_sign else np.sign( mapSz[k] )
        for j in range( nn ):
            d_Vbar = 0.5 * ( d_Hel[k,j,0,0] + d_Hel[k,j,1,1] )
            d_Vz[k,j] = ( 0.25*(H00 - H11)*(d_Hel[k,j,0,0] - d_Hel[k,j,1,1]) + H01*d_Hel[k,j,0,1] ) \
                        / np.sqrt( 0.25*(H00 - H11)**2 + np.abs( H01 )**2 )
            d_nucP[k,j] = -d_Vbar
            d_nucP[k,j] += -d_Vz[k,j] * sgn
    _nm_apply( T, d_nucP, d_nucP_nm )

    #Update nuclear momentum to full time-step
    for k in range( nb ):
        for j in range( nn ):
            nP[k,j] += 0.5 * delt * d_nucP_nm[k,j]

    #Generalized-Langevin closing half-kick, only for calls with a step index (full step, delt2):
    #dissipative force from the momentum history, the next precomputed noise sample, the implicit
    #friction factor, then the history shifts by one lag with the new normal-mode momentum last
    if( gle and has_step ):
        nmem = memK.shape[1]; per = Ffluci.shape[1]
        for k in range( nb ):
            for j in range( nn ):
                acc = 0.0
                for l in range( 1, nmem ):
                    acc += memK[k,l] * memP[k,j,nmem-l]
                Fdiss[k,j] = -1 / mass[j] * acc * delt_ref
                Ffluc[k,j] = Ffluci[k, (step+1) % per]
                nP[k,j] += 0.5 * delt * ( Fdiss[k,j] + Ffluc[k,j] )
                nP[k,j] *= 1 / ( 1.0 + delt * ( gamma + 0.5 * delt_ref * memK[k,0] ) / ( 2 * mass[j] ) )
                for l in range( nmem - 1 ):
                    memP[k,j,l] = memP[k,j,l+1]
                memP[k,j,nmem-1] = nP[k,j]
    _nm_apply( Tt, nP, nucP )

@njit( cache=True )
def _magnus_adaptive( delt, sz_tol, max_iter,
                      nucR, nucP, mapSx, mapSy, mapSz, d_nucP, d_nucP_nm,
                      Vz, d_Vz, nm_freq, T, Tt, mass, jit_id, prm, Hel, d_Hel, Hc, dHc, Rc, bracket,
                      step, gle, gamma, delt_ref, memK, memP, Ffluci, Fdiss, Ffluc ):

    #Compiled spin_magnus_adaptive (langevin None or 'generalized'). Returns 0 for a plain step, 1 for a step split
    #at an Sz crossing, -1 if the bisection failed (bracket then holds lo, hi for the error message).
    nb, nn = nucR.shape

    #save (spin_magnus_save)
    s_nucR = nucR.copy(); s_nucP = nucP.copy(); s_d_nucP_nm = d_nucP_nm.copy()
    s_Sx = mapSx.copy(); s_Sy = mapSy.copy(); s_Sz = mapSz.copy()
    Sz_0    = _mean1( mapSz )
    mapSz_0 = mapSz.copy()   #per-bead signs coming into the step
    #Generalized Langevin: the trial full step's closing block rewrites Fdiss/Ffluc and shifts memP
    #by one lag, so keep what undoing that needs (the oldest lag memP[:,:,0] that gets shifted out)
    if( gle ):
        s_Fdiss = Fdiss.copy(); s_Ffluc = Ffluc.copy(); s_mem0 = memP[:,:,0].copy()
    nosign  = np.zeros( nb )

    #Try the full time-step first - most steps do not cross
    _magnus_step( delt, False, False, nosign, nucR, nucP, mapSx, mapSy, mapSz, d_nucP, d_nucP_nm,
                  Vz, d_Vz, nm_freq, T, Tt, mass, jit_id, prm, Hel, d_Hel, Hc, dHc, Rc,
                  True, step, gle, gamma, delt_ref, memK, memP, Ffluci, Fdiss, Ffluc )
    if( np.sign( _mean1( mapSz ) ) == np.sign( Sz_0 ) ):
        return 0

    #mapSz changed sign within the step: undo the trial step's GLE update (the probes and the delt1
    #sub-step below never run a closing block, so this one restore serves them all)
    if( gle ):
        Fdiss[:] = s_Fdiss; Ffluc[:] = s_Ffluc
        nmem = memP.shape[2]
        for k in range( nb ):
            for j in range( memP.shape[1] ):
                for l in range( nmem - 1, 0, -1 ):
                    memP[k,j,l] = memP[k,j,l-1]
                memP[k,j,0] = s_mem0[k,j]

    #bisect for the crossing time delt1
    lo = 0.0; hi = delt; delt1 = 0.0; found = False
    for itr in range( max_iter ):
        trial = 0.5 * ( lo + hi )
        nucR[:] = s_nucR; nucP[:] = s_nucP; d_nucP_nm[:] = s_d_nucP_nm
        mapSx[:] = s_Sx; mapSy[:] = s_Sy; mapSz[:] = s_Sz
        _magnus_step( trial, True, False, nosign, nucR, nucP, mapSx, mapSy, mapSz, d_nucP, d_nucP_nm,
                      Vz, d_Vz, nm_freq, T, Tt, mass, jit_id, prm, Hel, d_Hel, Hc, dHc, Rc,
                  False, step, gle, gamma, delt_ref, memK, memP, Ffluci, Fdiss, Ffluc )
        Sz_trial = _mean1( mapSz )
        if( np.abs( Sz_trial ) < sz_tol ):
            delt1 = trial; found = True
            break
        if( np.sign( Sz_trial ) != np.sign( Sz_0 ) ):
            hi = trial
        else:
            lo = trial

    if( not found ):
        bracket[0] = lo; bracket[1] = hi
        return -1

    #Retake the step as delt1 followed by delt2, the delt1 force pinned to the incoming surface
    nucR[:] = s_nucR; nucP[:] = s_nucP; d_nucP_nm[:] = s_d_nucP_nm
    mapSx[:] = s_Sx; mapSy[:] = s_Sy; mapSz[:] = s_Sz
    sgn0 = np.sign( mapSz_0 )
    _magnus_step( delt1, False, True, sgn0, nucR, nucP, mapSx, mapSy, mapSz, d_nucP, d_nucP_nm,
                  Vz, d_Vz, nm_freq, T, Tt, mass, jit_id, prm, Hel, d_Hel, Hc, dHc, Rc,
                  False, step, gle, gamma, delt_ref, memK, memP, Ffluci, Fdiss, Ffluc )

    #Momentum rescaling along the centroid NAC (mass-weighted)
    Vz_bar = _mean1( Vz )
    Pc = np.empty( nn )
    _mean0( nucR, Rc[0] ); _mean0( nucP, Pc )
    jit_hel_kernel( jit_id, Rc, prm, Hc, dHc )
    kappa = 0.5 * ( Hc[0,0,0] - Hc[0,1,1] )
    Delta = Hc[0,0,1]
    NACmw = np.empty( nn ); Pmw_bar = np.empty( nn )
    for j in range( nn ):
        dkappa = 0.5 * ( dHc[0,j,0,0] - dHc[0,j,1,1] )
        dDelta = dHc[0,j,0,1]
        NAC = 0.5 * ( Delta * dkappa - kappa * dDelta ) / ( kappa**2 + np.abs( Delta )**2 )
        Pmw_bar[j] = Pc[j] / np.sqrt( mass[j] )
        NACmw[j]   = NAC / np.sqrt( mass[j] )
    nrm2 = NACmw[0]**2
    for j in range( 1, nn ):
        nrm2 += NACmw[j]**2
    unit = NACmw / np.sqrt( nrm2 )
    Pmw_i = Pmw_bar[0] * unit[0]
    for j in range( 1, nn ):
        Pmw_i += Pmw_bar[j] * unit[j]
    KE_i = 0.5 * Pmw_i**2

    if( Sz_0 > 0 or KE_i > 2 * Vz_bar ):
        #hop: rescale the momentum along the NAC, and move the force to the new surface
        KE_f = KE_i + 2 * Vz_bar * np.sign( Sz_0 )
        Pmw_f = np.sign( Pmw_i ) * np.sqrt( 2 * KE_f )
        for k in range( nb ):
            for j in range( nn ):
                nucP[k,j] += np.sqrt( mass[j] ) * ( Pmw_f - Pmw_i ) * unit[j]
                d_nucP[k,j] += 2 * d_Vz[k,j] * sgn0[k]
    else:
        #frustrated hop: reflect the momentum along the NAC
        for k in range( nb ):
            for j in range( nn ):
                nucP[k,j] += -2 * np.sqrt( mass[j] ) * Pmw_i * unit[j]
    _nm_apply( T, d_nucP, d_nucP_nm )

    #Now propagate for the second part of the step
    _magnus_step( delt - delt1, False, False, nosign, nucR, nucP, mapSx, mapSy, mapSz, d_nucP, d_nucP_nm,
                  Vz, d_Vz, nm_freq, T, Tt, mass, jit_id, prm, Hel, d_Hel, Hc, dHc, Rc,
                  True, step, gle, gamma, delt_ref, memK, memP, Ffluci, Fdiss, Ffluc )
    return 1
