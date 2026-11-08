import numpy as np

import mash_rpmd

#Born-Oppenheimer dynamics on the LOWER adiabatic surface, as a thin subclass of mash_rpmd.
#
#The MASH nuclear force is -dVbar - dVz*sign(Sz) on every bead, so with the spin held in the
#southern hemisphere it is exactly the lower-adiabat force -d(Vbar - Vz). bo_rpmd therefore runs
#mash_rpmd unchanged -- same integrators (spin_magnus_adaptive, compiled or numpy), same
#generalized Langevin thermostat, same ring polymer, same output files -- with the spin put on the
#south pole (Sx, Sy, Sz) = (0, 0, -1) at the start and again after EVERY time-step (after_step).
#
#Within one time-step the spin can only rotate a little away from the pole (by ~2*l*delt, with
#l = sqrt(Vz^2 + (NAC.v)^2)), so Sz never reaches 0 and the adaptive integrator never sees a
#crossing, i.e. never hops or rescales the momentum. If a step ever does end with Sz >= 0 (a
#time-step far too large for the nonadiabatic coupling), the run stops with an error instead of
#continuing on a wrong surface.
#
#There are no quantum jumps. The outputs are mash_rpmd's: mapSz.dat is -1 throughout, output.dat
#holds the lower-surface energy, and weights.dat/jump.dat carry only the trivial row 0.

class bo_rpmd( mash_rpmd.mash_rpmd ):

    def __init__( self, nstates, nnuc=1, nbds=1, beta=1.0, mass=1.0, potype=None, potparams=None,
                  nucR=None, nucP=None, centroid_bool=True, langevin=None, langevin_params=None,
                  seed=None, init_memP=None, init_Ffluci=None, verbose=True ):

        super().__init__( nstates, nnuc, nbds, beta, mass, potype, potparams, nucR=nucR, nucP=nucP,
                          spinmap_bool=True, centroid_bool=centroid_bool, bead_bool=False,
                          langevin=langevin, langevin_params=langevin_params, seed=seed,
                          init_memP=init_memP, init_Ffluci=init_Ffluci,
                          jump_index=None, jump_gap=None, verbose=verbose )
        self.methodname = 'BO-RPMD'
        self.init_map_spin()

    #####################################################################

    def init_map_spin( self, init_state=None ):

        #Always the south pole (the lower adiabat), whatever init_state is asked for: no random
        #draw, and a sampling factor of 1 (nothing is sampled)
        self.mapSx = np.zeros( self.nbds )
        self.mapSy = np.zeros( self.nbds )
        self.mapSz = -np.ones( self.nbds )
        self.sample_fac = 1.0

    #####################################################################

    def after_step( self, step ):

        #The step just taken must have stayed on the lower surface; then put the spin back on the
        #pole (in place: the integrator holds these arrays) so that it cannot drift over many steps
        Sz = np.mean( self.mapSz )
        if( not Sz < 0.0 ):
            print( 'ERROR: bo_rpmd: the spin reached the upper hemisphere within time-step', step,
                   '(mean mapSz =', Sz, '), so that step was not taken on the lower adiabat;',
                   'reduce the time-step delt' )
            exit()
        self.mapSx[:] = 0.0
        self.mapSy[:] = 0.0
        self.mapSz[:] = -1.0
