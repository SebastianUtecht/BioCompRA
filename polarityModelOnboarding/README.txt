Scripts introducing the elements of the polarity adhesion model first presented in https://doi.org/10.1016/j.isci.2020.100830 gradually,
as the final script can be a bit confusing if introduced all at once. If you are already comfortable with using PyTorch and effective slicing
and broadcasting of arrays/Tensors you can probably just skip to 5 directly.

Folder contains scripts numbered in intended 'introduction order':

0_SimpleCellModelling: Contains the simplest version of the model. Cells are non-polar, have voronoi neighbors and are updated
		        according to damped Langevin dynamics.

1_SpeedingUpWPytorch:	Is essentially the same script w. the exception that everything is implemented in PyTorch to utilize speedup by GPU

2_GradsWPytorch: 	We utilize PyTorch backpropagation to keep track of gradients in model.

3_RefactoringCode: 	A refactoring of the code to avoid unnessesary calculations

4_ImplementingABP: 	We implement apicobasal polarity vectors

5_ImplementingPCP: 	We implement PCP vectors and ship everything to 3D.

6_OtherStuff:		Contains the following additions to the model: Cell division, Multiple cell types and a spherical bounding box.

Note that this folder contains a conda-environment .yaml file with the minimum requirements to run everything smoothly (I hope)
Some videos I recorded regarding these scripts and the thoughts behind them can be found on this ERDA-page:

https://sid.erda.dk/cgi-sid/ls.py?share_id=fgff6L9PC7

The page also contains a nice GUI of the 2D model, which can be found to play around in and test small hypothesises.

If you have any questions feel free to ask me. 

And finally, if I have made any mistakes please contact me so I can fix it at: 
sebastian.utecht@nbi.ku.dk


