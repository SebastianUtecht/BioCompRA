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
# 8:    WNT9B emitters                      (WNT9BC)    # Not indexed in alpha and beta tensors
# 9:    WNT11 emitters                      (WNT11C)    # Not indexed in alpha and beta tensors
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
        self.true_neighbour_max = 50                        # maximum number of true nearest neighbour a cell has
        self.dt             = sim_dict['dt']                # timestep
        self.sqrt_dt        = np.sqrt(self.dt)              # square root of timestep (calculated here once, as to not do it every timestep)
        self.eta            = sim_dict['eta']               # noise strength
        self.not_polar_eta  = sim_dict['not_polar_eta']     # noise strength for non-polar cells (MPC and IC cells move than their polar counterparts)
        self.lambdas        = torch.tensor(sim_dict['lambdas'], device=self.device, dtype=self.dtype)           # interaction strengths
        self.UEC_alpha, self.vesicle_alpha, self.tube_alpha = sim_dict['alphas']                                # Alpha values for cells (Facilitates the formation of vesicles and tubes)
        self.NPC_bias      = sim_dict['NPC_bias']           # Bias for the NPC cells to move randomly as they did last time step
        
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
        self.nematic_pcp    = sim_dict['nematic_pcp']          # Boolean which decides if the S2 and S3 terms in the potential should be absolute values
        self.update_UB      = sim_dict['update_UB']         # Boolean for if the UB cells should update
        
        # Additional adhesion parameters
        self.UB_neph_str   = sim_dict['UB_neph_str']        # Strength of nonpolar adhesion between UB and nephron cells

        #TODO: TUBES ONLY REPULSE OVER SHORT DISTANCES. NOTHING ELSE
        # Attraction parameters
        self.dist_prox_adhesion_str = sim_dict['dist_prox_adhesion_str']        # strength of adhesion between distal and proximal cells to prevent mixing
        self.NPC_distance           = 2.0                                       # Distance below which NPCs will adhere to each other
    
        #TODO: THIS NEEDS TO BE CHANGED SUCH THAT THE WNT9B IS EXUDED FROM THE STALK UB CELLS AND WNT11B FROM THE TIP UB CELLS
        # WNT-MPC cell activation and recruitment parameters
        self.wnt9b_init_box = torch.tensor(sim_dict['wnt9b_init_box'], device=self.device, dtype=self.dtype)            # Box in which the WNT9B concentration is initialized
        self.wnt11_init_box = torch.tensor(sim_dict['wnt11_init_box'], device=self.device, dtype=self.dtype)            # Box in which the WNT11B concentration is initialized

        #TODO: activation deats have been changed to a list of 3 elements: [location of the wnt9b signal,location of the cube, cube sides]
        activation_deats = sim_dict['activation_deats']                                                           
        self.activation_loc = torch.tensor(activation_deats[0], device=self.device, dtype=self.dtype)
        self.activation_cube_loc = activation_deats[1]
        self.activation_cube_side = activation_deats[2]


        self.iREC_evo, self.iREC_alpha_evo , self.iREC_evo_tot_time, self.iREC_times  = self.make_iREC_evolution(sim_dict['iREC_time_arr']) # Evolution of the iREC cells. (After activation of MPCs)
        self.polar_time = torch.sum(self.iREC_times[:1]) + 1            # Time when the cells start to polarize
        self.i_ves_time_start = self.polar_time                         # Time when the vesicle formation starts
        self.i_ves_time_end   = torch.sum(self.iREC_times[:2]) + 1      # Time when the vesicle formation ends
        self.recruitment_stop = sim_dict['recruitment_stop']            # Recruitment stops once a set number of NPC cells have become nephron cells
        self.recruitment_delay = sim_dict['recruitment_delay']          # Delay before recruitment starts
        self.iREC_idx  = torch.tensor([],dtype=torch.int, device=self.device)   # Indeces of iREC cells (used for the evolution of the iREC cells)
        self.iREC_timing = torch.tensor([],dtype=torch.int, device=self.device) # Timing of the iREC cells (used for the evolution of the iREC cells)
        self.REC_IC_ratio   = sim_dict['REC_IC_ratio']                  # Ratio of REC to IC cells when for recruitment of MPC (Might be deprecated) 
        self.use_assimilation        = sim_dict['use_assimilation']     # Boolean for if assimilation should be used #TODO: FIGURE OUT WHAT THIS DOES

        # Chemoattractive paramaters for tip UB cells
        self.UB_chemo_diff_coef = sim_dict['UB_chemo_diff_coef']        # Diffusion coefficient of the chemoattractant
        self.UB_chemo_str = sim_dict['UB_chemo_str']                    # Strength of the chemoattractant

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
        self.wnt11_no_prox   = sim_dict['wnt11_no_prox']      # Boolean for if the WNT gradient should be used in the assimilation phase
        self.gamma          = sim_dict['gamma']             # Strength of the potential initially making the cells form a vesicle
        
        # Stuff that is is initalized empty
        self.beta_tensor = None                 # Tensor for the beta values of the cells. Initialized in the init_cells() function       
        self.d = None                           # Tensor for the distances between cells. Initialized in the potential() function
        self.idx = None                         # Tensor for the indeces of the nearest neighbours. Initialized in the potential() function
        self.assimilation = False               # Bool for if the assimilation has begun
        self.recruitment_stopped = False        # Bool for if the recruitment has stopped
        self.using_chemo_atr = False            # Bool for if the chemoattractant is used

        # Setting the random seed of the simuation
        torch.manual_seed(self.random_seed)     # Setting the random seed for the simulation (Torch)

    #Function for deleting indices from a tensor
    def torch_delete(self, tensor, indices):
        mask = torch.ones(tensor.numel(), dtype=torch.bool, device=self.device)
        mask[indices] = False
        return tensor[mask]
    
    #Function for making the tensors outlining the evolution of the iREC cells
    def make_iREC_evolution(self, time_arr):
        #number of timesteps for each phase
        pref_time       = int(time_arr[0] / self.dt)
        i_ves_time      = int(time_arr[1] / self.dt)
        ves_time        = int(time_arr[2] /self.dt)
        i_tube_time     = int(time_arr[3] /self.dt)
        tot_time        = int((np.array(time_arr) / 0.2).sum())

        # Lambda values for the non-polar part of the evolution from MPC to iREC/REC
        non_polar_pref  = torch.ones(pref_time, device=self.device)
        non_polar_ives= torch.linspace(1,0,i_ves_time, device=self.device)
        non_polar_rest  = torch.zeros(ves_time + i_tube_time, device=self.device)
        non_polar_part  = torch.cat((non_polar_pref, non_polar_ives, non_polar_rest), axis=0)
        non_polar_part = non_polar_part.to(self.device)

        # Lambda values for the polar part of the evolution from MPC to iREC/REC
        polar_end_vals  = self.lambdas[4][1:]
        polar_ipref     = torch.zeros((pref_time,3), device=self.device)
        polar_ives_part1= torch.linspace(0,1, i_ves_time, device=self.device)
        polar_ives      = torch.zeros((i_ves_time, 3), device=self.device)
        polar_ives[:,0] = polar_ives_part1
        polar_ves       = torch.zeros((ves_time, 3), device=self.device)
        polar_ves[:,0]  = torch.ones(ves_time, device=self.device)
        polar_itube     = torch.linspace(0,1, i_tube_time, device=self.device)
        polar_itube     = polar_end_vals[None:,] * polar_itube[:,None]
        polar_itube[:,0]= torch.linspace(1.0,polar_end_vals[0], i_tube_time, device=self.device)
        polar_part      = torch.cat((polar_ipref, polar_ives, polar_ves, polar_itube) , axis=0)
        polar_part = polar_part.to(self.device)

        # Lambda values for the total evolution from MPC to iREC/REC
        total = torch.cat((non_polar_part[:,None],polar_part), axis=1)

        # Alpha values for the total evolution from MPC to iREC/REC
        alpha_pref_ipref= torch.zeros(pref_time, device=self.device)
        alpha_ives      = torch.ones(i_ves_time, device=self.device) * self.vesicle_alpha 
        alpha_ves       = torch.ones(ves_time, device=self.device) * self.vesicle_alpha
        alpha_itube     = torch.linspace(self.vesicle_alpha, self.tube_alpha, i_tube_time, device=self.device)
        alpha_total     = torch.cat((alpha_pref_ipref, alpha_ives, alpha_ves, alpha_itube))
        
        return total, alpha_total, tot_time, torch.tensor([pref_time, i_ves_time, ves_time, i_tube_time], device=self.device, dtype=torch.int)
    
    # FunctIon for finding k nearest neighbours via cKDTree (Still implemented on CPU only, so kinda slow w. transfer and all)
    # NOT WRITTEN SELF
    @staticmethod
    def find_potential_neighbours(x, k=100, distance_upper_bound=np.inf, workers=-1):
        tree = cKDTree(x)
        d, idx = tree.query(x, k + 1, distance_upper_bound=distance_upper_bound, workers=workers)
        return d[:, 1:], idx[:, 1:]

    # Function for finding voronoi neighbours (True neighbours) inthe potential neighbours
    # NOT WRITTEN SELF
    def find_true_neighbours(self, d, dx):
        with torch.no_grad():
            z_masks = []
            i0 = 0
            batch_size = 250
            i1 = batch_size
            while True:
                if i0 >= dx.shape[0]:
                    break

                n_dis = torch.sum((dx[i0:i1, :, None, :] / 2 - dx[i0:i1, None, :, :]) ** 2, dim=3)
                n_dis += 1000 * torch.eye(n_dis.shape[1], device=self.device, dtype=self.dtype)[None, :, :]

                z_mask = torch.sum(n_dis < (d[i0:i1, :, None] ** 2 / 4), dim=2) <= self.seethru
                z_masks.append(z_mask)

                if i1 > dx.shape[0]:
                    break
                i0 = i1
                i1 += batch_size
        z_mask = torch.cat(z_masks, dim=0)
        return z_mask
    

    # Function implementing spherical bounds around a give point and with a given radius
    # The bounds are thought of as elastic stroma that is deformed by the expanding nephron and thereby exude a spring potential on the cells
    def bound(self, x, affected_idx):
        affected_cells = x[affected_idx]

        if self.bound_type == 'matrigel':
            bound_dists = torch.sqrt(torch.sum((self.bound_loc - affected_cells)**2, dim=1))
            max_dist    = torch.max(bound_dists)
            v_add       = (1/2 * self.bound_str * bound_dists**2) / max_dist
            v_add       = torch.nan_to_num(v_add, nan=0.0, posinf=0.0, neginf=0.0)
            return torch.sum(v_add)

        elif self.bound_type == 'sphere':
            if self.two_sphere_bc:
                bound1_dists= torch.sqrt(torch.sum((self.bound1_loc -  affected_cells)**2, dim=1))
                bound2_dists= torch.sqrt(torch.sum((self.bound2_loc -  affected_cells)**2, dim=1))
                v_add1      = torch.where(bound1_dists > self.bound1_radius, 1/2 * self.bound_str * (bound1_dists - self.bound1_radius)**2, 0.0)
                v_add2      = torch.where(bound2_dists > self.bound2_radius, 1/2 * self.bound_str * (bound2_dists - self.bound2_radius)**2, 0.0)
                v_add       = torch.min(v_add1, v_add2)

            else:
                bound1_dists= torch.sqrt(torch.sum((self.bound1_loc -  affected_cells)**2, dim=1))
                v_add       = torch.where(bound1_dists > self.bound1_radius, 1/2 * self.bound_str * (bound1_dists - self.bound1_radius)**2, 0.0)
            
            v_add           = torch.nan_to_num(v_add, nan=0.0, posinf=0.0, neginf=0.0)

            return v_add

        elif self.bound_type == 'cube':
            bound_dists = affected_cells - self.bound_loc

            # if not self.augment_cube:
            bound_dists = torch.abs(bound_dists)
            bound_dists = torch.max(bound_dists - self.bound_ext, torch.zeros_like(bound_dists))
            v_add       = (1/2 * self.bound_str * bound_dists**2)
            
            
            v_add       = torch.nan_to_num(v_add, nan=0.0, posinf=0.0, neginf=0.0)
            v_add       = torch.sum(v_add)
            upper_z_potential = torch.where( affected_cells[:,2] > (self.bound_loc[2]), 1/2 * self.bound_str * (affected_cells[:,2] - self.bound_loc[2])**2, 0.0)
            upper_z_potential = torch.sum(upper_z_potential)

            return v_add + upper_z_potential
        
    # Potential for initially orienting the apical basal polarity of iREC cells when they initially form
    # the renal vesicle
    def gauss_grad(self, d, dx, ives_idx, connection_mask):
        with torch.no_grad():
            gauss           = torch.exp(-(d ** 2) * 0.04)
            zero_gauss      = torch.zeros_like(gauss, device=self.device, dtype=self.dtype)
            zero_gauss[ives_idx] = gauss[ives_idx]
            zero_gauss          *= connection_mask
            grad            = torch.sum((zero_gauss[:, :, None] * dx * d[:,:,None]), dim=1)
        return grad
    
    # Potential that aligns the planar cell polarity of cells near the source of the WNT perpendicular to the WNT gradient.
    def WNT_grad(self, x, dx, idx, z_mask, tube_idx):
        with torch.no_grad():
            tube_x, tube_dx, tube_idx_idx = x[tube_idx], dx[tube_idx], idx[tube_idx]
            tube_neigh_pos  = x[tube_idx_idx]
            tube_z          = z_mask[tube_idx]

            #TODO: Find z-threshold value for wnt11 emitters
            #TODO: TEST THIS!!!
            wnt11_emitters = x[self.p_mask_true == 9]
            WNT_x_dists     = torch.sqrt(torch.sum((wnt11_emitters[None,:,:] - tube_x[:,None,:])**2, dim=2))
            WNT_neigh_dists = torch.sqrt(torch.sum((wnt11_emitters[None,None,:,:] - tube_neigh_pos[:,:,None,:])**2, dim=3))


            WNT_x           = torch.exp( -WNT_x_dists / self.diff_coef).mean(dim=1)
            WNT_neigh       = torch.exp( -WNT_neigh_dists / self.diff_coef).mean(dim=2)

            WNT_grad_  = (WNT_x[:,None] - WNT_neigh) * tube_z
            
            tot_WNT_grad = torch.sum((WNT_grad_)[:,:,None].expand(WNT_neigh.shape[0], WNT_neigh.shape[1],3) * tube_dx, dim=1)
            tot_WNT_grad[torch.sum(tot_WNT_grad, dim=1) != 0.0] /= torch.sqrt(torch.sum(tot_WNT_grad[torch.sum(tot_WNT_grad, dim=1)  != 0.0] ** 2, dim=1))[:, None]
            tot_WNT_grad = torch.nan_to_num(tot_WNT_grad, nan=0.0, posinf=0.0, neginf=0.0)

        return tot_WNT_grad, WNT_x_dists

    def UEC_chemo_atr_pot(self, x, p_mask_true):
        # UEC cells are attracted to the tip of the ureteric bud by a chemoattractant

        NPC_pos = x[p_mask_true == 0]

        # WHY IS THIS IN A NO GRAD CONTEXT???
        with torch.no_grad():
            wnt11_emitters = x[p_mask_true == 9]

        #TODO: TEST THIS!!!
        wnt11_dists = torch.sqrt(torch.sum((NPC_pos[:,None] - wnt11_emitters[None,:])**2, dim=2))
        chemo_pot = torch.exp( -wnt11_dists / self.UEC_chemo_diff_coef).mean(dim=1)
        chemo_pot = torch.nan_to_num(chemo_pot, nan=0.0, posinf=0.0, neginf=0.0)
    
        return torch.sum(chemo_pot)
    
    # Main potential function
    def potential(self, x, p, q, p_mask, l, a, idx, d, tstep):
        # Find neighbours
        full_n_list = x[idx]
        dx = x[:, None, :] - full_n_list
        z_mask = self.find_true_neighbours(d, dx)

        # Minimize size of z_mask and reorder idx and dx
        sort_idx = torch.argsort(z_mask.int(), dim=1, descending=True)
        z_mask = torch.gather(z_mask, 1, sort_idx)
        dx = torch.gather(dx, 1, sort_idx[:, :, None].expand(-1, -1, 3))
        idx = torch.gather(idx, 1, sort_idx)
        m = torch.max(torch.sum(z_mask, dim=1)) + 1
        z_mask = z_mask[:, :m]
        num_neighbors = torch.sum(z_mask, dim=1)
        dx = dx[:, :m]
        idx = idx[:, :m]

        p_mask_true         = p_mask.clone() # We keep the true p_mask
        p_mask              = p_mask.clone() # Used so we don't overwrite the original p_mask
        p_mask[p_mask == 8] = 1              # WNT9B emitters are UB cells
        p_mask[p_mask == 9] = 1              # WNT11 emitters are UB cells

        # If the simulation is in the assimilation phase, the cells are updated to the new cell types
        if self.assimilation:
            p_mask[p_mask == 5] = 0     # pPC are mostly treated as NPC
            p_mask[p_mask == 6] = 3     # iPC are treated as iDC
            p_mask[p_mask == 7] = 4     # PC are treated as DC    

        # Mask that contains information about what type of cells are interacting
        interaction_mask = torch.cat((p_mask[:,None].expand(p_mask.shape[0], idx.shape[1])[:,:,None], p_mask[idx][:,:,None]), dim=2)

        # Masks for different types of interactions

        # All interactions involving NPCs
        NPC_tot_mask = torch.any(interaction_mask == 0, dim=2)  

        # Mask for interactions between NPCs intermediate distal cells (also intermediate proximal cells if assimilation is on)
        NPC_iDC_mask = torch.sum(interaction_mask == torch.tensor([0,3], device=self.device), dim=2) == 2
        NPC_iDC_mask = torch.logical_or( torch.sum(interaction_mask == torch.tensor([3,0], device=self.device), dim=2) == 2, NPC_iDC_mask)

        # Mask for interactions between NPCs and UB cells
        NPC_UB_mask = torch.sum(interaction_mask == torch.tensor([0,1], device=self.device), dim=2) == 2
        NPC_UB_mask = torch.logical_or( torch.sum(interaction_mask == torch.tensor([1,0], device=self.device), dim=2) == 2, NPC_UB_mask)

        # Mask for interactions between UB cells and all nephron cells (iDC, DC, iPC, PC) if assimilation is on
        UB_iDC_mask = torch.sum(interaction_mask == torch.tensor([1,3], device=self.device), dim=2) == 2
        UB_iDC_mask = torch.logical_or( torch.sum(interaction_mask == torch.tensor([3,1], device=self.device), dim=2) == 2, UB_iDC_mask)
        UB_DC_mask  = torch.sum(interaction_mask == torch.tensor([1,4], device=self.device), dim=2) == 2
        UB_DC_mask  = torch.logical_or( torch.sum(interaction_mask == torch.tensor([4,1], device=self.device), dim=2) == 2, UB_DC_mask)
        UB_DCiDC_mask = torch.logical_or(UB_iDC_mask, UB_DC_mask)

        # Mask for interactions between intermediate nephron cells and nephron cells (iDC, DC, iPC, PC) if assimilation is on
        iDC_iDC_mask    = torch.sum(interaction_mask == torch.tensor([3,3], device=self.device), dim=2) == 2
        DC_iDC_mask     = torch.sum(interaction_mask == torch.tensor([3,4], device=self.device), dim=2) == 2
        DC_iDC_mask     = torch.logical_or( torch.sum(interaction_mask == torch.tensor([4,3], device=self.device), dim=2) == 2, DC_iDC_mask)
        iDC_DCiDC_mask  = torch.logical_or(iDC_iDC_mask, DC_iDC_mask)

        # Mask for interactions between DC-DC and all DC cells
        DC_DC_mask  = torch.sum(interaction_mask == torch.tensor([4,4], device=self.device), dim=2) == 2
        allDC_mask  = torch.logical_or(iDC_DCiDC_mask, DC_DC_mask) 

        # Normalise dx
        # NOT WRITTEN SELF
        d = torch.sqrt(torch.sum(dx**2, dim=2))
        dx = dx / d[:, :, None]

        l_i     = l[:, None, :].expand(p.shape[0], idx.shape[1], -1)
        l_j     = l[idx, :]
        l_min   = torch.min(l_i, l_j)

        if torch.sum(allDC_mask) > 0:
            # This section sets it so, that every interaction between iREC particles have a relaxation distance of 2
            # Except for the very early iREC recruits which still have increasing l0.
            with torch.no_grad():
                add_arr1 = torch.zeros_like(l_min[iDC_DCiDC_mask], device=self.device)
                add_arr1[:,0] = (1 - torch.sum(l_min[iDC_DCiDC_mask], dim=1))
                add_arr2      = torch.roll(add_arr1, 1, dims=1)
                mask1   = l_i[iDC_DCiDC_mask][:,0] > 0.0
                mask2   = l_j[iDC_DCiDC_mask][:,0] > 0.0
                mask    = torch.logical_or(mask1, mask2)
                add_arr = torch.where(mask[:,None], add_arr1, add_arr2)
                l_min[iDC_DCiDC_mask] += add_arr

        # Setting the interaction between UB and iDC and DC cells to be non-polar
        l_min[UB_DCiDC_mask]  = torch.tensor([self.UB_neph_str, 0, 0, 0], device=self.device, dtype=self.dtype)
        
        #Finding the alpha values used for the interactions (minimum value of the two interacting cells)
        # NOT WRITTEN SELF
        a_i = a[:, None].expand(p.shape[0], idx.shape[1])
        a_j = a[idx]
        a_min = torch.min(a_i, a_j)[:,:,None].expand(a_i.shape[0], a_i.shape[1], 3)

        # Setting the polarities such that the final potential can be calculated 
        # In one big cross product
        # NOT WRITTEN SELF
        pi = p[:, None, :].expand(p.shape[0], idx.shape[1], 3)
        pj = p[idx]
        qi = q[:, None, :].expand(q.shape[0], idx.shape[1], 3)
        qj = q[idx]

        # Use avg. q or not? The result seems to be almost the same, but the avg. q is used in the paper
        avg_q = qi

        # Mask of cells with PCP polarity
        aniso_mask = l_min[:,:,3] > 0.0

        # Code here facilitates wedging between cells with PCP polarity
        ts = (avg_q * dx).sum(axis = 2)
        angle_dx = avg_q * ts[:,:,None]

        angle_dx[~aniso_mask] = dx[~aniso_mask]

        # NOT WRITTEN SELF
        pi_tilde = pi - a_min * angle_dx
        pj_tilde = pj + a_min * angle_dx
    
        # Calculating the potential
        polar_mask0 = torch.sum(l_i[:,:,1:], dim=2) > 0.0
        polar_mask1 = torch.sum(l_j[:,:,1:], dim=2) > 0.0
        interactions_w_polarity = torch.logical_and(polar_mask0, polar_mask1)

        pi_tilde[interactions_w_polarity] = pi_tilde[interactions_w_polarity]/torch.sqrt(torch.sum(pi_tilde[interactions_w_polarity] ** 2, dim=1))[:, None]               # The p-tildes are normalized
        pj_tilde[interactions_w_polarity] = pj_tilde[interactions_w_polarity]/torch.sqrt(torch.sum(pj_tilde[interactions_w_polarity] ** 2, dim=1))[:, None]
        
        # Doing cross products for the potential
        # NOT WRITTEN SELF
        S1 = torch.sum(torch.cross(pj_tilde, dx, dim=2) * torch.cross(pi_tilde, dx, dim=2), dim=2)            # Calculating S1 (The ABP-position part of S). Scalar for each particle-interaction. Meaning we get array of size (n, m) , m being the max number of nearest neighbors for a particle
        S2 = torch.sum(torch.cross(pi_tilde, qi, dim=2) * torch.cross(pj_tilde, qj, dim=2), dim=2)            # Calculating S2 (The ABP-PCP part of S).
        S3 = torch.sum(torch.cross(qi, dx, dim=2) * torch.cross(qj, dx, dim=2), dim=2)                        # Calculating S3 (The PCP-position part of S)

        # Setting the S2 and S3 terms to be absolute values (nematic PCP instead of vector)
        if self.nematic_pcp:
            S2 = torch.abs(S2)
            S3 = torch.abs(S3)

        # Setting interaction between cells, which are part of different part of the structure
        # Were this not here, every tube would fuse, and the tightly packed S-shape would be lost 
        if self.tube_wall_str:
            with torch.no_grad():
                wall_mask = (torch.sum(pi * pj , dim = 2) < 0.0) * (torch.sum(-dx * pj , dim = 2) < 0.0)    
                wall_mask = torch.logical_and(wall_mask , allDC_mask)
                l_min[wall_mask] = torch.tensor([self.tube_wall_str, 0.0, 0.0, 0.0], device=self.device, dtype=self.dtype)

        # NOT WRITTEN SELF
        S = l_min[:,:,0] + l_min[:,:,1] * S1 + l_min[:,:,2] * S2 + l_min[:,:,3] * S3
        Vij = z_mask.float() * (torch.exp(-d) - S * torch.exp(-d/5))
        Vij[NPC_tot_mask] = torch.where(d[NPC_tot_mask] > self.NPC_distance , 0.0, Vij[NPC_tot_mask])
        Vij = torch.nan_to_num(Vij, nan=0.0, posinf=0.0, neginf=0.0)
        Vij_sum = torch.sum(Vij)

        # Applying the gamma potential for the vesicle formation
        # for a very short while after the vesicle has formed
        ives_idx = self.iREC_idx[(self.iREC_timing > self.i_ves_time_start) * (self.iREC_timing < self.i_ves_time_end)]
        if self.gamma > 0.0 and len(ives_idx) > 0:
            gauss_grad = self.gauss_grad(d, dx, ives_idx, iDC_DCiDC_mask)
            Vi       = torch.sum(self.gamma * p * gauss_grad, dim=1)
            Vi       = torch.nan_to_num(Vi, nan=0.0, posinf=0.0, neginf=0.0)
            Vij_sum -= torch.sum(Vi)
    
        # Applying the WNT-gradient potential for the tube formation
        tube_mask = l[:,-1] > 0.0
        if self.wnt11_no_prox:
            tube_mask *= (~(p_mask_true ==  6)) * (~(p_mask_true ==  7)) 
        tube_idx = torch.argwhere(tube_mask)[:,0]

        if self.WNT_str > 0.0 and len(tube_idx) > 0:
            WNT_grad_, WNT_x_dists   = self.WNT_grad(x=x, dx=dx, idx=idx, z_mask=z_mask, tube_idx=tube_idx)
            S4          = (1.0 - torch.sum(q[tube_idx] * WNT_grad_, dim=1)**2)
            cells_affected = WNT_x_dists < self.WNT_c
            
            Vij_sum    -= self.WNT_str * torch.sum(cells_affected * S4)
        
        # Applying the chemoattractant potentialfor the the NPC cells to be attracted to the tip of the ureteric bud
        if self.UEC_chemo_str > 0.0:
            UEC_chemo_pot = self.UEC_chemo_atr_pot(x=x, p_mask_true=p_mask_true)
            Vij_sum -= self.UEC_chemo_str * UEC_chemo_pot
        
        # If bounds are present we apply the potential
        if self.bound_str > 0.0:
            affected_idx = torch.argwhere(torch.any(l[:,1:], dim=1))[:,0]
            bc      =  self.bound(x=x, affected_idx = affected_idx)
            Vij_sum += torch.sum(bc)
        
        V_pr_cell = torch.sum(Vij, dim=1)
        V_pr_cell[affected_idx] += bc

        return Vij_sum, int(m), idx, V_pr_cell, num_neighbors




    # TODO: Refactor this function to make it cleaner
    # Function that progresses the simulation one time step
    def time_step(self, x, p, q, p_mask, l, a, tstep):

        # Update seethru if it is to stop
        if tstep == (self. seethru_stop + 1):
            self.seethru = 0

        # Start with cell division
        division, x, p, q, p_mask, l, a, self.beta_tensor = self.cell_division(x=x, p=p, q=q, p_mask=p_mask, l=l, a=a, tstep=tstep)

        # Idea: only update _potential_ neighbours every x steps late in simulation
        # For now we do this on CPU, so transfer will be expensive
        # NOT WRITTEN SELF
        k = self.update_k(self.true_neighbour_max)
        k = min(k, len(x) - 1)

        # We find potential neighbours
        # PARTLY WRITTEN SELF
        if self.update_neighbors_bool(tstep, division):
            d, idx = self.find_potential_neighbours(x.detach().to("cpu").numpy(), k=k)
            self.idx = torch.tensor(idx, dtype=torch.long, device=self.device)
            self.d = torch.tensor(d, dtype=self.dtype, device=self.device)
        idx = self.idx
        d = self.d

        # Normalise p, q
        with torch.no_grad():
            cells_w_polarity = torch.sum(l[:,1:], dim=1) > 0.0
            p[cells_w_polarity] /= torch.sqrt(torch.sum(p[cells_w_polarity] ** 2, dim=1))[:, None]          # Normalizing p. Only the non-zero polarities are considered.
            q[cells_w_polarity] /= torch.sqrt(torch.sum(q[cells_w_polarity] ** 2, dim=1))[:, None]          # Normalizing q. Only the non-zero polarities are considered.

            p[~cells_w_polarity] = torch.tensor([0,0,0], device=self.device, dtype=self.dtype)
            q[~cells_w_polarity] = torch.tensor([0,0,0], device=self.device, dtype=self.dtype)

        # Calculate potential
        V, self.true_neighbour_max, idx, e, num_neighbors = self.potential(x, p, q, p_mask, l, a, idx, d, tstep=tstep)

        # Backpropagation
        V.backward()

        # Time-step
        with torch.no_grad():
            # The gradients are found
            x_grads = x.grad
            p_grads = p.grad
            q_grads = q.grad

            #Different cell types are updated differently
            #UEC is almost never updated, as we treat it statically
            #MPC is updated with a large eta to facilitate greater random movement
            
            # Masks for the different cell types are found
            UB_mask = torch.logical_or(torch.logical_or((p_mask == 1), (p_mask == 8)), (p_mask == 9))
            recruited_NPCs = torch.stack([(p_mask == 3), (p_mask == 4), (p_mask == 6), (p_mask == 7)], dim=0).any(dim=0)
            unrecruited_NPCs = torch.stack([(p_mask == 0), (p_mask == 5)], dim=0).any(dim=0)
            
            #We update the all the recruited NPCs (iDC, DC , iPC, PC)
            x[recruited_NPCs] += -x_grads[recruited_NPCs] * self.dt + self.eta * torch.empty(*x[recruited_NPCs].shape, dtype=self.dtype, device=self.device).normal_() * self.sqrt_dt
            p[recruited_NPCs] += -p_grads[recruited_NPCs] * self.dt + self.eta * torch.empty(*x[recruited_NPCs].shape, dtype=self.dtype, device=self.device).normal_() * self.sqrt_dt
            q[recruited_NPCs] += -q_grads[recruited_NPCs] * self.dt + self.eta * torch.empty(*x[recruited_NPCs].shape, dtype=self.dtype, device=self.device).normal_() * self.sqrt_dt
           

            # TODO: KIG PÅ DET HER OG SKRIV EN ORDENTLIG LØSNING NÅR DU IKKE ER DUMT TRÆT.
            #We update the unrecruited NPCs (NPC and pPC)
            unrecruited_npcs_idx = torch.nonzero(unrecruited_NPCs, as_tuple=True)[0]
            # With a probability of NPC_bias we sample from the prior NPCs
            sampled_prior_npcs = self.prior_npc_idx[torch.rand(self.prior_npc_idx.shape[0], device=self.device) < self.NPC_bias]
            random_moves[sampled_prior_npcs] = self.prior_npcs_moves[sampled_prior_npcs]
            random_moves = self.not_polar_eta * torch.empty(*x[unrecruited_NPCs].shape, dtype=self.dtype, device=self.device).normal_() * self.sqrt_dt
            x[unrecruited_NPCs] += -x_grads[unrecruited_NPCs] * self.dt + random_moves

            #We update the UEC cells
            if  self.update_UB:
                x[UB_mask] += (-x_grads[UB_mask] * self.dt + self.eta * torch.empty(*x[UB_mask].shape, dtype=self.dtype, device=self.device).normal_() * self.sqrt_dt)
                p[UB_mask] += (-p_grads[UB_mask] * self.dt + self.eta * torch.empty(*x[UB_mask].shape, dtype=self.dtype, device=self.device).normal_() * self.sqrt_dt)
                q[UB_mask] += (-q_grads[UB_mask] * self.dt + self.eta * torch.empty(*x[UB_mask].shape, dtype=self.dtype, device=self.device).normal_() * self.sqrt_dt)

            #Gradiants are zero'd out
            p.grad.zero_()
            q.grad.zero_()
            x.grad.zero_()

        #If any iREC cells are present, we check whether they should evolve to REC cells
        if len(self.iREC_timing) > 0:
            self.iREC_timing += 1                                                                   #Incrementing the timing of the iREC cells        
            fin_REC_bool = self.iREC_timing >= self.iREC_evo_tot_time                               #Checking if any iREC cells should evolve to REC cells
            if torch.any(fin_REC_bool):
                fin_REC_idx = self.iREC_idx[fin_REC_bool]                                           #Finding the indices of the iREC cells that should evolve to REC cells
                if self.use_assimilation:
                    p_mask[fin_REC_idx] = torch.where(p_mask[fin_REC_idx] == 3, 4, 8).type(torch.int)   #Changing the cell type to REC
                else:
                    p_mask[fin_REC_idx] = 4                                                         #Changing the cell type to REC
                removal_idx = torch.argwhere(torch.isin(self.iREC_idx, fin_REC_idx))[:,0]           #Delete the indices of the new REC cells off the iREC lists
                self.iREC_idx = self.torch_delete(self.iREC_idx, removal_idx)                       #Delete the indices of the new REC cells off the iREC lists
                self.iREC_timing = self.torch_delete(self.iREC_timing, removal_idx)                 #Delete the timing of the new REC cells off the iREC lists
                l[fin_REC_idx] = self.lambdas[4]                                                    #Setting the lambda and alpha values of the new REC cells
                a[fin_REC_idx] = self.tube_alpha
                self.beta_tensor[fin_REC_idx] = self.betas[4]                                       #Setting the beta values of the new REC cells
            l[self.iREC_idx] = self.iREC_evo[self.iREC_timing]                                      #Updating the lambda values of the iREC cells
            a[self.iREC_idx] = self.iREC_alpha_evo[self.iREC_timing]                                #Updating the alpha values of the iREC cells            

        # Check for new types
        # If we havent reached the recruitment stop, we check for new recruits
        start_recruitment = tstep > self.recruitment_delay
        end_recruitment = torch.sum(p_mask == 4) + torch.sum(p_mask == 3)
        if self.use_assimilation:
            end_recruitment += torch.sum(p_mask == 7) + torch.sum(p_mask == 8)   
            
        end_recruitment = end_recruitment >= self.recruitment_stop
        
        if (end_recruitment and not self.recruitment_stopped) and self.use_assimilation:
            p_mask[p_mask == 6] = 0
            self.recruitment_stopped = True

        if start_recruitment and not end_recruitment:
            
            # Finding MPC distances to the WNT source and monte carlo sample them according
            # To diffusion in order to find changing cells 
            WNT_dists = torch.sqrt(torch.sum((self.activation_loc -  x)**2, dim=1))

            if self.activation_type == "sphere":
                cells_within_act = WNT_dists < self.activation_radius
            elif self.activation_type == "cube":
                cells_within_act = torch.logical_and(torch.logical_and(torch.abs(self.activation_cube_loc[0] - x[:,0]) < self.activation_cube_side[0], 
                                                                      torch.abs(self.activation_cube_loc[1] - x[:,1]) < self.activation_cube_side[1]), 
                                                                      torch.abs(self.activation_cube_loc[2] - x[:,2]) < self.activation_cube_side[2])
                cells_within_act *= x[:,2] < self.activation_cube_loc[2]
            else:
                raise ValueError("Activation type not recognized")
            
            changing_cells   = cells_within_act * (p_mask == 0)
            changing_cells  *= (torch.exp(-WNT_dists / self.diff_coef) 
                                > (torch.rand_like(changing_cells, dtype=self.dtype, device=self.device)) / self.dt )
            
            # If vesicle is already formed then newly activated cells should only attach to the 
            # bottom of the structure. This is facilitated by introducing primed MPC cells that only
            # start evolving when close to a threshold neighbors of not l3 activated iREC cells.
            if self.assimilation:
                new_primed_cells_idx = torch.argwhere(changing_cells)[:,0]
                p_mask[new_primed_cells_idx] = 6
                
                primed_cells_idx = torch.argwhere(p_mask == 6)[:,0]
                primed_cells_pos = x[primed_cells_idx]
                primed_cell_close_to_dest = torch.sum((primed_cells_pos - chemo_atr_dest)**2, dim=1) < self.chemo_dist_deact**2
                changing_cells_idx = torch.argwhere(p_mask == 6)[:,0][primed_cell_close_to_dest]

            else: 
                changing_cells_idx = torch.argwhere(changing_cells)[:,0]
                if not self.using_chemo_atr:
                    num_l1_cells = torch.sum(torch.any(l[p_mask == 3][:,1:], dim=1))
                    num_l1_cells += torch.sum(p_mask == 4)
                    if num_l1_cells > self.chemo_atr_threshold: #(torch.sum(p_mask == 3) + torch.sum(p_mask == 4) ) > self.chemo_atr_threshold: #Before: torch.sum(l[p_mask == 3][:,1] > 0)
                        self.using_chemo_atr = True
                        if self.use_assimilation:
                            self.assimilation = True

            if not(torch.any(changing_cells)):
                return x, p, q, p_mask, l, a, e, num_neighbors
            else: 
                REC_IC_mask = torch.rand(len(changing_cells_idx), device=self.device) < self.REC_IC_ratio
                iREC_cells = changing_cells_idx[REC_IC_mask]
                IC_cells = changing_cells_idx[~REC_IC_mask]

                
                # If assimilation has begun the iREC cells behave slightly differently
                if self.assimilation:
                    p_mask[iREC_cells] = 7
                else:
                    p_mask[iREC_cells] = 3
                
                self.beta_tensor[iREC_cells] = self.betas[3]

                p_mask[IC_cells] = 2

                if not(torch.any(self.iREC_idx)):
                    self.iREC_idx   = iREC_cells.clone()
                    self.iREC_timing= torch.zeros_like(iREC_cells)
                else:
                    self.iREC_idx   = torch.cat((self.iREC_idx,iREC_cells), dim=0)
                    self.iREC_timing= torch.cat((self.iREC_timing,torch.zeros_like(iREC_cells)), dim=0)

                l[IC_cells] = self.lambdas[2]
                a[IC_cells] = self.alphas[2]

        return x, p, q, p_mask, l, a, e, num_neighbors
    

