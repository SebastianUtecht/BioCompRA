### Imports ###
import numpy as np
import torch
from scipy.spatial import cKDTree
import os
import itertools
import pickle
from time import time
import json

### NOTICE: NOT ALL CODE IN THIS FILE IS WRITTED BY ME (Sebastian Utecht)
### The main model model is based on the paper:  "Theoretical tool bridging cell polarities with development of robust morphologies"
### And the version of the model used here is based on the code from the repository: https://github.com/juliusbierk/polar
### The code from here on will contain comments outlining what I have written myself and what I have not.

##### alpha and lambda indexing #####
# 0:    Unrecruited NPCs                    (NPC)
# 1:    Ureteric Bud                        (UB)
# 2:    Interstitial cells                  (IC)
# 3:    Intermediate distal cells           (iDC)
# 4:    Distal cells                        (DC)
# 5:    Primed proximal cells               (pPC)
# 6:    Intermediate proximal cells         (iPC)
# 7:    Proximal cells                      (PC)
# 8:    WNT11 emitters                      (WNT11C)    # Not indexed in alpha and beta tensors
# 9:    WNT9B emitters                      (WNT9BC)    # Not indexed in alpha and beta tensors
#######################################

# Class which contains the simulation parameters and functions for the simulation
class Simulation:
    def __init__(self, sim_dict):
        # Setting the simulation parameters

        # General stuff
        self.device         = sim_dict['device']            # 'cuda' or 'cpu'
        self.dtype          = sim_dict['dtype']             # datatype
        self.yield_every    = sim_dict['yield_every']       # Number of timesteps between each yield of data
        self.random_seed    = sim_dict['random_seed']       # Random seed for the simulation

        # Main model parameters
        self.k              = 100
        self.true_neighbour_max = 50     # maximum number of true nearest neighbour a cell has
        self.dt             = sim_dict['dt']                # timestep
        self.sqrt_dt        = np.sqrt(self.dt)              # square root of timestep (calculated here once, as to not do it every timestep)
        self.eta            = sim_dict['eta']               # noise strength
        self.not_polar_eta  = sim_dict['not_polar_eta']     # noise strength for non-polar cells (MPC and IC cells move than their polar counterparts)
        self.lambdas        = torch.tensor(sim_dict['lambdas'], device=self.device, dtype=self.dtype)           # interaction strengths
        self.UEC_alpha, self.vesicle_alpha, self.tube_alpha = sim_dict['alphas']                                # Alpha values for cells (Facilitates the formation of vesicles and tubes)
        
        self.alphas         = torch.tensor([0.0,
                                            self.UEC_alpha,
                                            0.0,
                                            self.vesicle_alpha,
                                            self.vesicle_alpha,
                                            0.0,
                                            self.vesicle_alpha,
                                            self.vesicle_alpha,],
                                            device=self.device, dtype=self.dtype) # -- || --
        

        self.betas          = torch.tensor(sim_dict['betas'], device=self.device, dtype=self.dtype)             # Beta values for cells (Rate of division)
        self.max_cells      = sim_dict['max_cells']         # Maximum number of cells in the simulation. Simulation will break at this point.
        self.abs_s2s3       = sim_dict['abs_s2s3']          # Boolean which decides if the S2 and S3 terms in the potential should be absolute values
        self.UEC_update_strength = sim_dict['UEC_update_strength']  # Strength of the UEC update (Almost alway 0, but kept as a variable for future use)

        #TODO: TUBES ONLY REPULSE OVER SHORT DISTANCES. NOTHING ELSE
        # Attraction parameters
        self.l3_l1_adhesion_str = sim_dict['l3_l1_adhesion_str']            # Strength of the l3-l1 adhesion between iREC/REC cells in order to prevent too much mixing
        self.MPC_distance       = sim_dict['MPC_distance']                  # Distance at which MPC cells start to interact with other cells
    
        #TODO: THIS NEEDS TO BE CHANGED SUCH THAT THE WNT9B IS EXUDED FROM THE STALK UB CELLS AND WNT11B FROM THE TIP UB CELLS
        # WNT-MPC cell activation and recruitment parameters
        activation_deats = sim_dict['activation_deats']
        self.activation_type = activation_deats[0]                                                              
        self.activation_loc = torch.tensor(activation_deats[1], device=self.device, dtype=self.dtype)
        if self.activation_type == 'sphere':
            self.activation_radius = activation_deats[2]
        elif self.activation_type == 'cube':
            self.activation_cube_loc = activation_deats[2]
            self.activation_cube_side = activation_deats[3]
        else:
            raise ValueError('Activation type not recognized') 
        
        self.iREC_evo, self.iREC_alpha_evo , self.iREC_evo_tot_time, self.iREC_times  = self.make_iREC_evolution(sim_dict['iREC_time_arr']) # Evolution of the iREC cells. (After activation of MPCs)
        self.polar_time = torch.sum(self.iREC_times[:1]) + 1            # Time when the cells start to polarize
        self.i_ves_time_start = self.polar_time                         # Time when the vesicle formation starts
        self.i_ves_time_end   = torch.sum(self.iREC_times[:2]) + 1      # Time when the vesicle formation ends
        self.recruitment_stop = sim_dict['recruitment_stop']            # Recruitment stops once a set nunber of MPC cells have become REC cells
        self.recruitment_delay = sim_dict['recruitment_delay']          # Delay before recruitment starts
        self.iREC_idx  = torch.tensor([],dtype=torch.int, device=self.device)   # Indeces of iREC cells (used for the evolution of the iREC cells)
        self.iREC_timing = torch.tensor([],dtype=torch.int, device=self.device) # Timing of the iREC cells (used for the evolution of the iREC cells)
        self.REC_IC_ratio   = sim_dict['REC_IC_ratio']                  # Ratio of REC to IC cells when for recruitment of MPC (Might be deprecated) 
        self.use_assimilation        = sim_dict['use_assimilation']     # Boolean for if assimilation should be used

        # 'Armpit' parameters 
        self.pit_loc = torch.tensor(sim_dict['pit_sphere'][0], device=self.device, dtype=self.dtype)    # Cells in the "armpit" of the ureteric bud where adhesion is stronger
        self.pit_radius = sim_dict['pit_sphere'][1]                                                     # Radius of the "armpit" sphere

        # Chemoattractive paramaters for tip UEC
        self.tip_loc = torch.tensor(sim_dict['tip_sphere'][0], device=self.device, dtype=self.dtype)    # Location of the tip UEC cells
        self.tip_radius = sim_dict['tip_sphere'][1]                                                     # Radius of the tip UEC cells
        self.UEC_chemo_diff_coef = sim_dict['UEC_chemo_diff_coef']                                      # Diffusion coefficient of the chemoattractant
        self.UEC_chemo_str = sim_dict['UEC_chemo_str']                                                  # Strength of the chemoattractant


        # iREC/REC bound parameters
        self.bound_type     = sim_dict['bound_type']
        if sim_dict['bound_deats']:
            bound_deats = sim_dict['bound_deats']
            if self.bound_type == 'sphere':
                if len(bound_deats) == 5:
                    self.two_sphere_bc = True
                    self.bound1_loc      = torch.tensor(bound_deats[0], device=self.device, dtype=self.dtype)
                    self.bound1_radius   = bound_deats[1]
                    self.bound2_loc      = torch.tensor(bound_deats[2], device=self.device, dtype=self.dtype)
                    self.bound2_radius   = bound_deats[3]
                    self.bound_str      = bound_deats[4]
                else:
                    self.two_sphere_bc = False
                    self.bound1_loc      = torch.tensor(bound_deats[0], device=self.device, dtype=self.dtype)
                    self.bound1_radius   = bound_deats[1]
                    self.bound_str      = bound_deats[2]
            elif self.bound_type == 'matrigel':
                self.bound1_loc = torch.tensor(bound_deats[0], device=self.device, dtype=self.dtype)
                self.bound_str = bound_deats[1]
            elif self.bound_type == 'cube':
                self.bound_loc  = torch.tensor(bound_deats[0], device=self.device, dtype=self.dtype)
                self.bound_ext  = torch.tensor(bound_deats[1], device=self.device, dtype=self.dtype)
                self.bound_str  = bound_deats[2]
        else:
            self.bound_str = False
        
        # Additional potential parameters parameters
        self.diff_coef      = sim_dict['diff_coef']         # Diffusion coefficient for WNT gradient
        self.WNT_str        = sim_dict['WNT_str']           # Strength of WNT gradient
        self.WNT_c          = sim_dict['WNT_c']             # Distance at which the WNT gradient will not influence direction of tubulogenisis 
        self.no_assim_WNT   = sim_dict['no_assim_WNT']      # Boolean for if the WNT gradient should be used in the assimilation phase
        self.avg_q          = sim_dict['avg_q']             # Boolean which decides if the average q should be used in the potential. Most often False
        self.gamma          = sim_dict['gamma']             # Strength of the potential initially making the cells form a vesicle
        self.chemo_atr_N    = sim_dict['chemo_atr_N']       # Number of iREC cells that exude a chemoattractant
        self.chemo_diff_coef= sim_dict['chemo_diff_coef']   # Diffusion coefficient of the chemoattractant
        self.chemo_atr_str  = sim_dict['chemo_atr_str']                # Strength of the chemoattractant
        self.chemo_attract_iREC: bool = sim_dict['chemo_attract_iREC'] # Boolean for if the chemoattractant should be used for iREC cells
        
        # Stuff that is is initalized empty
        self.beta_tensor = None                 # Tensor for the beta values of the cells. Initialized in the init_cells() function       
        self.d = None                           # Tensor for the distances between cells. Initialized in the potential() function
        self.idx = None                         # Tensor for the indeces of the nearest neighbours. Initialized in the potential() function
        self.assimilation = False               # Bool for if the assimilation has begun
        self.recruitment_stopped = False        # Bool for if the recruitment has stopped
        self.using_chemo_atr = False            # Bool for if the chemoattractant is used

        # Setting the random seed of the simuation
        torch.manual_seed(self.random_seed)     # Setting the random seed for the simulation (Torch)
