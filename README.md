# Plain props

Small everyday things as 3D models, built by code in Blender: baskets, beehives, buckets, crates, fences, jars, ladders, lamps, mushrooms, ropes, stools and benches, sheaves, standing stones, firewood.

Every family is one script. A number (the seed) gives one piece, another number gives another piece, and the same number always gives the same piece. Sizes are in metres.

    bash setup/install.sh                               # Linux: Blender as a Python module
    bash setup/run.sh tools/family.py baskets 0 5       # pieces 0 to 4, results in results/baskets

Each piece comes as a full `.glb`, a `_light.glb` with two lighter versions and a simple hull, and two pictures. `tools/gate.py` opens the finished file again and tests it: holes, loose parts, faces inside out, size, materials.

To build on GitHub's machines, change `families/order.txt` on `main`, or start the workflow `families` by hand. The pieces of the last run lie on the branch `results`, which is written anew by every run, and at the run as the artifact `pieces` for some days.

`tools/check.py` lists what may be in this repository. It runs before every build.

## Fine pieces
`fine/` holds eight pieces made with full care (crate, bucket, stool, bench, ladder, fence, chopping block, log hive; each with a sheet that says what happened to it): a high model of several million triangles with worn edges, dents, cracks and nails, baked with Cycles onto a game model of a few thousand triangles (colour, normal, and one map with occlusion, roughness and metal), plus two far forms. One machine for each piece, its gate and pictures included: a push that changes `fine/order.txt` starts it. `fine/trial.txt` starts a quick look first.
The wood is scanned, not painted: Wood Planks (Amal Kumar) and Weathered Brown Planks (Dimitrios Savva, Rico Cilliers) from Poly Haven, Bark Willow 02 (Charlotte Baglioni) from Poly Haven, TreeEnd004 from ambientCG, all CC0. `fine/sources.json` has the pages and checksums; `python tools/scans.py scans` brings them.
