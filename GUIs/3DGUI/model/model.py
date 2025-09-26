### Imports ###
import numpy as np
import torch
from scipy.spatial import cKDTree
import os
import itertools
import pickle
from time import time
import json


### Simulation ###
class Simulation:
    """
    Simulation class for running a cell-based model with polarity-based interactions

    This class handles the initialization and execution of the simulation, including the management
    of cell states, interactions, and the application of forces based on cell polarity.
    """

    def __init__(self, sim_dict):
        """
        Initializes the simulation with the given parameters.

        Parameters:
            sim_dict (dict): A dictionary containing simulation parameters.

        Returns:
            None
        """

        # Stuff for tensors
        self.device         = sim_dict['device']            # Device for tensor operations. 'cuda' for GPU acceleration otherwise 'cpu'
        self.dtype          = sim_dict['dtype']             # Data type for tensors. float32 or float64

        # Simulation parameters
        self.k              = 100                           # Number of nearest neighbors to consider
        self.true_neighbour_max     = 50                    # Maximum number of true neighbors in former timestep
        self.dt             = sim_dict['dt']                # Size of timestep for simulation
        self.sqrt_dt        = np.sqrt(self.dt)              # Square root of time step. We calculate it here instead of in the update loop
        self.eta            = sim_dict['eta']               # Noise strength
        self.lambdas        = torch.tensor(sim_dict['lambdas'], device=self.device, dtype=self.dtype)   # Lambda values determining cell interactions
        self.yield_every    = sim_dict['yield_every']       # How many timesteps between data yields
        self.random_seed    = sim_dict['random_seed']       # Random seed for reproducibility

        # stuff we need to initialize
        self.d      = None                                  # Distances to nearest neighbors
        self.idx    = None                                  # Indices of nearest neighbors

        # Set random seed
        torch.manual_seed(self.random_seed)                 # For reproducibility

    @staticmethod
    def find_potential_neighbours_tree(x, k=100, distance_upper_bound=np.inf, workers=-1):
        """
        Finds k nearest neighbors for each point in x. This is done via cKDTree,
        which is constructed on CPU. This should at some point be rectified to
        take place on the GPU.

        Parameters:
            x (torch.Tensor): Input data points.
            k (int): Number of nearest neighbors to find.
            distance_upper_bound (float): Maximum distance for neighbors.
            workers (int): Number of parallel workers to use.

        Returns:
            d (torch.Tensor): Distances to the nearest neighbors not including the point itself.
                Dimensions: (len(x), k)
            idx (torch.Tensor): Indices of the nearest neighbors not including the point itself.
                Dimensions: (len(x), k)
        """

        tree = cKDTree(x)               # Constructing the KDTree
        d, idx = tree.query(x, k + 1, distance_upper_bound=distance_upper_bound, workers=workers)   # Querying the KDTree
        return d[:, 1:], idx[:, 1:]     # Returning distances and indices of nearest neighbors

    def get_voronoi_mask(self, d, dx):
        """
        Constructs a boolean voronoi mask to the neighbors found via find_potential_neighbours_tree().

        Parameters:
            d (torch.Tensor): Distances to the nearest neighbors not including the point itself.
                Dimensions: (len(x), k)
            dx (torch.Tensor): Differences between points and their neighbors.
                Dimensions: (len(x), k, 3)

        Returns:
            voronoi_mask (torch.Tensor): Boolean mask indicating true neighbors.
                Dimensions: (len(x), k)
        """

        with torch.no_grad():           # Disable gradient tracking as we don't want the simulation to optimize this
            voronoi_masks = []          # We  need to batch the construction of voronoi masks to avoid memory issues. 
            i0 = 0                      # Start index for batching
            batch_size = 1024           # Batch size for constructing voronoi masks. Adjust according to available vRAM
            i1 = batch_size             # End index for batching
            while True:                 # Loop until all points are processed
                if i0 >= dx.shape[0]:   # If start index is beyond the last point, break
                    break

                n_dis = torch.sum((dx[i0:i1, :, None, :] / 2 - dx[i0:i1, None, :, :]) ** 2, dim=3)              # If any cell C is closer to the AB-midpoint than A or B, then A and B are not neighbors
                n_dis += 1000 * torch.eye(n_dis.shape[1], device=self.device, dtype=self.dtype)[None, :, :]     # Add a large value to the diagonal to avoid self-neighboring

                voronoi_mask = torch.sum(n_dis < (d[i0:i1, :, None] ** 2 / 4), dim=2) == 0                      # Construct voronoi mask
                voronoi_masks.append(voronoi_mask)                                                              # Append voronoi mask to the list

                if i1 > dx.shape[0]:
                    break
                i0 = i1
                i1 += batch_size
        voronoi_mask = torch.cat(voronoi_masks, dim=0)      # Concatenate all voronoi masks
        return voronoi_mask                                 # Return the final voronoi mask

    def get_neighbors(self,x):
        """
        Find the voronoi neighbors of all cells.
        And shorten the tensors to include only the minimum of false neighbors.

        Parameters:
            x (torch.Tensor): Input tensor of shape (N, 3) where N is the number of points.

        Returns:
            d (torch.Tensor): Distances to the nearest neighbors not including the point itself.
                Dimensions: (len(x), m), where m is the maximum number of true neighbors found.
            idx (torch.Tensor): Indices of the nearest neighbors not including the point itself.
                Dimensions: (len(x), m), where m is the maximum number of true neighbors found.
            voronoi_mask (torch.Tensor): Boolean mask indicating true neighbors.
                Dimensions: (len(x), m), where m is the maximum number of true neighbors found.
            dx (torch.Tensor): Differences between points and their neighbors.
                Dimensions: (len(x), m, 3)
    """

        idx = self.idx
        full_n_list = x[idx]                                      
        dx = x[:, None, :] - full_n_list
        voronoi_mask = self.get_voronoi_mask(self.d, dx)

        # Minimize size of voronoi_mask and reorder idx and dx
        sort_idx = torch.argsort(voronoi_mask.int(), dim=1, descending=True)        # We sort the boolean voronoi mask in descending order, i.e 1,1,1,...,0,0
        voronoi_mask = torch.gather(voronoi_mask, 1, sort_idx)                      # Reorder voronoi_mask
        dx = torch.gather(dx, 1, sort_idx[:, :, None].expand(-1, -1, 3))            # Reorder dx
        idx = torch.gather(idx, 1, sort_idx)                                        # Reorder idx
        m = torch.max(torch.sum(voronoi_mask, dim=1)) + 1                           # Finding new maximum number of true neighbors
        self.true_neighbour_max = m                                                 # Saving it so we can use it again later
        voronoi_mask = voronoi_mask[:, :m]                                          # Shorten voronoi_mask
        dx = dx[:, :m]                                                              # Shorten dx
        idx = idx[:, :m]                                                            # Shorten idx

        # Normalise dx
        d = torch.sqrt(torch.sum(dx**2, dim=2))                                     # Calculate w. new ordering
        dx = dx / d[:, :, None]                                                     # Normalize dx (also new ordering)

        return d, dx, idx, voronoi_mask                                             # Return all the goods
    
    def potential(self, x, p, q, p_mask, idx):
        """
        Calculate the potential energy between particles.

        Parameters:
            x (torch.Tensor): Positions of the particles.
            p (torch.Tensor): Apicobasal polarities of the cells
            q (torch.Tensor): Planar cell polarity of the cells
            p_mask (torch.Tensor): Mask denoting different cell types. Is bool in this implementation (only 2 cell types)
            idx (torch.Tensor): Indices of neighboring particles.

        Returns:
            V_sum (float): The total potential energy.
        """

        #Get the true neighbor distances, dx and more reordered and reduced
        d, dx, idx, voronoi_mask = self.get_neighbors(x)        

        l = self.lambdas[None, None, :].expand(x.shape[0], idx.shape[1], 4)  # Using the same lambda array for all particles

        # Expanding ABP and PCP for easy cross products
        pi = p[:, None, :].expand(p.shape[0], idx.shape[1], 3)
        pj = p[idx]
        qi = q[:, None, :].expand(q.shape[0], idx.shape[1], 3)
        qj = q[idx]

        # All the S-terms are calculated
        S1 = torch.sum(torch.cross(pj, dx, dim=2) * torch.cross(pi, dx, dim=2), dim=2)      # Calculating S1 (The ABP-position part of S). Scalar for each particle-interaction. Meaning we get array of size (n, m) , m being the max number of nearest neighbors for a particle
        S2 = torch.sum(torch.cross(pi, qi, dim=2) * torch.cross(pj, qj, dim=2), dim=2)      # Calculating S2 (The ABP-PCP part of S).
        S3 = torch.sum(torch.cross(qi, dx, dim=2) * torch.cross(qj, dx, dim=2), dim=2)      # Calculating S3 (The PCP-position part of S)

        # Calculating S
        S = l[:,:,0] + l[:,:,1] * S1 + l[:,:,2] * S2 + l[:,:,3] * S3

        Vij = voronoi_mask.float() * (torch.exp(-d) - S * torch.exp(-d/5))      # Calculating the potential energy between particles masking out false interactions via voronoi_mask
        Vij_sum = torch.sum(Vij)                                                # Summing the potential energy contributions

        V = Vij_sum

        return V

    def init_simulation(self, x, p, q, p_mask):
        """
        Initiating simulation parameters by transforming ndarrays to tensors and the like.

        Parameters:
            x (np.ndarray): Cell positions.
            p (np.ndarray): Apicobasal polarities.
            q (np.ndarray): Planar cell polarities
            p_mask (np.ndarray) or None: Mask denoting different cell types. If None, all cells are considered the same type.

        Returns:
            Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]: The initialized tensors for cell positions, apicobasal polarities, planar cell polarities, and the particle mask.
            OR
            Tuple[torch.Tensor, torch.Tensor, torch.Tensor, None]: If p_mask is None, the last element is None.

        """

        # Check input lengths
        assert len(x) == len(p)
        assert len(q) == len(x)

        # Putting the data on the right device (GPU or CPU)
        x = torch.tensor(x, requires_grad=True, dtype=self.dtype, device=self.device)
        p = torch.tensor(p, requires_grad=True, dtype=self.dtype, device=self.device)
        q = torch.tensor(q, requires_grad=True, dtype=self.dtype, device=self.device)
        p_mask = None  # Mask for different cell types. Not relevant for this implementation, but kept here for compatibility with the animation function.
        return x, p, q, p_mask  # Returning the goods.
    
    def update_k(self, true_neighbour_max):
        """
        Updates the number of k nearest neighbors found in find_potential_neighbours_tree()
        based on the maximum number of true neighbors found in the last iteration.

        Parameters:
            true_neighbour_max (int): The maximum number of true neighbors found.

        Returns:
            k (int): The updated number of k nearest neighbors.

        """

        k = self.k
        fraction = true_neighbour_max / k       # Fraction between the maximimal number of nearest neighbors and the initial nunber of nearest neighbors we look for.
        if fraction < 0.25:                     # If fraction is small our k is too large and we make k smaller
            k = int(0.75 * k)
        elif fraction > 0.75:                   # Vice versa
            k = int(1.5 * k)
        self.k = k                              # We update k
        return k
    
    def update_neighbors_bool(self, tstep):
        """
        Returns whether to update potential neighbors or not

        Parameters:
            tstep (int): The current time step.
            division (bool): Whether cell division has occured in this timestep

        Returns:
            bool: Whether to update potential neighbors or not.

        """

        if tstep < 5_000:       # If cell division has occurred or we are in the early stages
            return True
        elif self.idx is None:                      # If we have not found any neighbors yet
            return True
        return (tstep % 20 == 0)                    # Otherwise we update every 20th step

    def time_step(self, x, p, q, p_mask, tstep):
        """
        Progresses the simulation by one time step.

        Parameters:
            x (torch.Tensor): The cell positions.
            p (torch.Tensor): The apicobasal polarities.
            q (torch.Tensor): The planar cell polarities.
            p_mask (torch.Tensor or None): The particle mask.
            tstep (int): The current time step.

        Returns:
            x (torch.Tensor): The updated cell positions.
            p (torch.Tensor): The updated apicobasal polarities.
            q (torch.Tensor): The updated planar cell polarities.
            p_mask (torch.Tensor or None): The updated particle mask.
        """

        # Idea: only update _potential_ neighbours every x steps late in simulation
        # For now we do this on CPU, so transfer will be expensive
        k = self.update_k(self.true_neighbour_max)      # Update k based on last iteration
        k = min(k, len(x) - 1)                          # No reason letting k be larger than number of cells
        if self.update_neighbors_bool(tstep): # Finding potential neighbors
            d,idx = self.find_potential_neighbours_tree(x.detach().to("cpu").numpy(), k=k)
            self.idx = torch.tensor(idx, dtype=torch.long, device=self.device)
            self.d = torch.tensor(d, dtype=self.dtype, device=self.device)
        idx = self.idx

        # Calculate potential
        V = self.potential(x, p, q, p_mask, idx)

        # Backpropagation
        V.backward()

        # Cell positions and polarities are updated according to overdamped langevin dynamics. 
        with torch.no_grad():
            x += -x.grad * self.dt + self.eta * torch.empty(*x.shape, dtype=self.dtype, device=self.device).normal_() * self.sqrt_dt
            p += -p.grad * self.dt + self.eta * torch.empty(*p.shape, dtype=self.dtype, device=self.device).normal_() * self.sqrt_dt
            q += -q.grad * self.dt + self.eta * torch.empty(*q.shape, dtype=self.dtype, device=self.device).normal_() * self.sqrt_dt

        # We zero out the gradients for next time step
        p.grad.zero_()
        q.grad.zero_()
        x.grad.zero_()

        #normalize p and q after altering them in the update timestep
        with torch.no_grad():
            p /= torch.sqrt(torch.sum(p ** 2, dim=1))[:, None]          # Normalizing p. Only the non-zero polarities are considered.
            q /= torch.sqrt(torch.sum(q ** 2, dim=1))[:, None]          # Normalizing q. Only the non-zero polarities are considered.

        return x, p, q, p_mask  #Returning the goods.

    def simulation(self, x, p, q, p_mask):
        """
        Runs the simulation.

        Parameters:
            x (torch.Tensor): The cell positions.
            p (torch.Tensor): The apicobasal polarities.
            q (torch.Tensor): The planar cell polarities.
            p_mask (torch.Tensor or None): The particle mask.
        
        Returns:
            Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor or None]: The updated cell positions, apicobasal polarities, planar cell polarities, and particle mask.
        """
        
        #Initializing simulation
        x, p, q, p_mask = self.init_simulation(x, p, q, p_mask) 

        tstep = 0
        while True:
            tstep += 1
            x, p, q, p_mask = self.time_step(x, p, q, p_mask, tstep)        #Advancing the simulation one timestep

            if tstep % self.yield_every == 0:                                #Yield data if we are at a 'yield step' or if we have too many cells and the simulation is aborted
                xx = x.detach().to("cpu").numpy().copy()                    #Copying data to CPU
                pp = p.detach().to("cpu").numpy().copy()
                qq = q.detach().to("cpu").numpy().copy()    
                if isinstance(p_mask, torch.Tensor):
                    pp_mask = p_mask.detach().to("cpu").numpy().copy()
                else:
                    pp_mask = None
                yield xx, pp, qq, pp_mask                                  # Yielding the data baybeeee
    
def save(data_tuple, name, output_folder):
    """
    Saves the simulation data to an .npy file.

    Parameters:
        data_tuple (Tuple): (p_mask, x, p, q)
        name (str): The name of the file (without extension).
        output_folder (str): The folder to save the file in.

    Returns:
        None, but saves the data
    """

    with open(f'{output_folder}/{name}.npy', 'wb') as f:
        pickle.dump(data_tuple, f)

def run_simulation(sim_dict):
    """
    External simulation runner.

    Parameters:
        sim_dict (dict): The simulation parameters and data.

    Returns:
        None
    """

    # Make the simulation runner object:
    data_tuple = sim_dict.pop('data')           # We don't want to save the data in a .json file so we pop it
    verbose    = sim_dict.pop('verbose')        # This is not really important info other, so we pop it too
    yield_steps, yield_every = sim_dict['yield_steps'], sim_dict['yield_every'] # How often to yield data

    assert len(data_tuple) == 4 or len(data_tuple) == 2, 'data must be tuple of either len 2 (for data generation) or 4 (for data input)'

    np.random.seed(sim_dict['random_seed'])     # Setting the random seed

    # The data tuple given in the simulation dictionary can either be pre-generated data
    # or it can be generated by a supplied data generation function
    if len(data_tuple) == 4:
        print('Using input data')
        p_mask, x, p, q = data_tuple            # Unpacking the data tuple
    else:
        # Data generation tuple construction: (data_gen, data_gen_args)
        print('Using data generation function')
        data_gen = data_tuple[0]                    
        p_mask, x, p, q = data_gen(*data_tuple[1])
        # if p_mask only has 1 type of entry we set it to None
        if isinstance(p_mask, np.ndarray) and np.unique(p_mask).size == 1:
            p_mask = None
        
    sim = Simulation(sim_dict)                  # Initializing an instance of the Simulation class
    runner = sim.simulation(x, p, q, p_mask)    # Making a runner

    output_folder = sim_dict['output_folder']   # The folder to save the output data

    # Create the output folder if it doesn't exist
    try: 
        os.mkdir(output_folder)
    except:
        pass

    # Initialize lists to store simulation data
    x_lst = [x]
    p_lst = [p]
    q_lst = [q]
    p_mask_lst = [p_mask]

    # Save the simulation dictionary
    with open(output_folder + '/sim_dict.json', 'w') as f:
        sim_dict['dtype'] = str(sim_dict['dtype'])
        json.dump(sim_dict, f, indent = 2)

    # Save the initial simulation data
    save((p_mask_lst, x_lst, p_lst,  q_lst), name='data', output_folder=output_folder)

    # Print the notes if verbose
    if verbose:
        notes = sim_dict['notes']
        print('Starting simulation with notes:')
        print(notes)

    i = 0       # Initialize the iteration counter
    t1 = time() # We timing stuff

    # Saving data at intervals specified by yield_every:
    for xx, pp, qq, pp_mask in itertools.islice(runner, yield_steps):
        i += 1
        if verbose:
            print(f'Running {i} of {yield_steps}   ({yield_every * i} of {yield_every * yield_steps})   ({len(xx)} cells)', end='\r')

        x_lst.append(xx)
        p_lst.append(pp)
        q_lst.append(qq)
        p_mask_lst.append(pp_mask)
        
        # Every 50 yield steps we dump the data
        if i % 50 == 0:
            save((p_mask_lst, x_lst, p_lst,  q_lst), name='data', output_folder=output_folder)
    
    if verbose:
        print(f'Simulation done, saved {i} datapoints')
        print('Took', time() - t1, 'seconds')

    save((p_mask_lst, x_lst, p_lst,  q_lst), name='data', output_folder=output_folder)  # Last iteration is saved