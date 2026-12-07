from yt.mods import *
pf = load("sloshing_nomag2_hdf5_plt_cnt_0100")
pc = PlotCollection(pf)
pc.add_projection("Density", 2)
