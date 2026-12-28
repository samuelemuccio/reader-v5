# Reader V5: whole rows of letters on sheets it was never trained on

**Where Reader V3 and Reader V4 show blobs and fragments, Reader V5 brings out row after row of writing: many more letters, whole
and easy to tell apart.**

Weights: [huggingface.co/domenicor046/reader-v5](https://huggingface.co/domenicor046/reader-v5)

## What is new

- **It reads in 3D.** V3 flattens the layers around the surface early. V5 takes in 21 layers around the surface and stays in 3D
  while it follows the strokes.
- **Built-in auto-focus.** For every spot of the page V5 finds the depth where the ink sits. It can also save the mesh moved
  onto that depth (`--refine-tifxyz`), ready for the next render.
- **Trained on whole letter strokes.** Standard supervised training, ink against blank papyrus, with BCE + Dice loss.
- **Straight from mesh to ink.** Give it a tifxyz mesh and a scan, local or online. No rendering step in between.

## Sheets it was never trained on

![PHerc0846B, never trained on: Reader V3 and Reader V5](figures/PHerc0846B.jpg)

**PHerc0846B, the full sheet.** Row after row of letters in one reading. Surface by
[David de Meij](https://github.com/daviddemeij/pherc0846b-wsmv3-herculabels).

![PHerc0332, never trained on: Reader V4 + V3 and Reader V5](figures/PHerc0332.jpg)

**PHerc0332, turns 31-30, the upper 4 cm.** Line under line, with letter shapes where Reader V4 + V3 shows fragments. Unrolling and
Reader V4 + V3 map by Forrest.

![NEW sheet of PHerc. Paris 3, r2-s007, never trained on: Reader V4 and Reader V5](figures/PHercParis3_r2s007.jpg)

**NEW SHEET: PHerc. Paris 3, published on 22 December 2026.** Two rows of writing stand out across the whole width where Reader V4
shows fragments. [Sheet r2-s007](https://dl.ash2txt.org/community-uploads/forrest/volcomp/PHercParis3/segments/paris3-ink-candidates-20261222/),
scan mirror and Reader V4 map by Forrest.

![PHerc1756p sheet 000051, never trained on: Reader V3 and Reader V5](figures/PHerc1756p_sheet51.jpg)

**PHerc1756p, a brand new 99 keV scan** of a scroll the reader never saw.
[Sheet 000051](https://dl.ash2txt.org/community-uploads/qual/PHerc1756p/sandwich-v5/segments/000051/) by Qual.

![PHerc0306B, never trained on: Reader V3 and Reader V5](figures/PHerc0306B.jpg)

**PHerc0306B, the First Letters line and the faint rows around it.** Segment by Warner and Bodill.

Reader V3 is always shown exactly as released.

## Get it and run it

```bash
git clone https://github.com/DomRusso2/reader-v5 && pip install ./reader-v5 huggingface_hub
hf download domenicor046/reader-v5 reader-v5.pt --local-dir .
```

For the GPU, install the CUDA build of [PyTorch](https://pytorch.org/get-started/locally/) first (on Windows plain `pip` brings the
CPU build). It reads 3 tiles at once and PyTorch then reserves about 1 GB on the card. `--batch-size 2` takes
about 0.8 GB and a little more time.

Read a surface volume you already rendered:

```bash
reader-v5 read-sv --sv segment.zarr --ckpt reader-v5.pt --out ink.png
```

Read straight from a mesh:

```bash
reader-v5 read-tifxyz --tifxyz my_segment/ --zarr https://.../scan.zarr --ckpt reader-v5.pt --out ink.png
```

- **Scans:** made for 8 to 9.4 µm scans. On a 2.4 µm scan add `--level 2`, which reads its 9.6 µm level.
- **In a hurry:** `--light` reads on two staggered grids. On large volumes on your own disk it takes about two thirds of the normal time.
  On small pages, or when the download takes most of the time, it saves little. The picture is close to the normal one but
  not the same, so check anything that matters with the normal reading.
- **Compressed scans:** the [volcomp copies](https://dl.ash2txt.org/community-uploads/forrest/volcomp/) by Forrest need the
  `volcomp-zarr` package from [volume-compressor](https://github.com/SuperOptimizer/volume-compressor/tree/HEAD/python).
- **Smaller downloads:** the public bucket also holds lossless copies of the scans, named like the scan with
  `-fast-q1-c64-v0.3.2.vcd3d.zarr` at the end. They need Python 3.12 or newer and `pip install "vc-delta3d[zarr]"`, and give the same layers with a quarter
  to a sixth of the download. They save time on a home line and cost a little on a very fast one. Some new scans exist only in this form.
- **The original network:** on an NVIDIA GPU the commands run it with faster kernels, and a grey level can round differently. `--plain`
  runs it as it was published.
- **Layer order:** V5 finds it by itself. When it is not sure it saves both readings, so you can keep the one that shows letters.

### Get the best reading out of your sheet

Start with one plain run. Then go through these steps, change one thing at a time, and keep what makes the rows and letters clearer.

1. **Check the layer order first.** `--direction both` saves the sheet read from both sides. The right one shows strokes in rows, the
   wrong one mostly noise. Keep the right one for all the next runs with `--direction forward` or `--direction reverse`.
2. **Try the size of the page.** `--scale 1.2` reads it a little larger, which can separate soft letters that run into each other.
   Compare it with the normal `--scale 1`.
3. **Try the depth.** `--view` sets how far apart the 21 layers are. Smaller values stay on your sheet, larger values look deeper.
   - Sheets packed tightly: `--view 0.5 0.6 0.75` keeps the next sheet out of the picture.
   - Finer 4.8 µm level (step 4): try `--view 1` and `--view 1.5`. Some strokes show up in only one of them, and `--view 1 1.5`
     brings both together in one map.
4. **Use the finer level of a 2.4 µm scan.** `--level 1 --scale 0.625` reads it at 4.8 µm and keeps the letters at the size V5 knows.
   It takes longer than `--level 2` and can bring out finer strokes.
5. **Nudge the surface.** V5 focuses by itself, and a small push can still help where sheets lie close together. Move your mesh by 2 to
   4 voxels along its normal, to one side and to the other, and compare. `--refine-tifxyz moved/` saves the mesh moved onto the ink,
   ready to be read again.
6. **Finish with `--passes 4`.** It also reads turned and mirrored copies and averages them, which makes the final map calmer. It takes
   about four times as long, so keep it for the last run.
7. **Set the display last.** The map is a relative ink score. Stretch it from about its median to its 99.5th percentile, then set the
   contrast you like. The map follows the mesh, so some pages need to be turned or mirrored to read.

Trust the strokes that stay in the same place from run to run. With `read-sv`, steps 1, 2, 6 and 7 work the same way.

### Try many settings, or read many sheets, in one go

Write one reading per line, with the same options as above, in a text file:

```
--direction both
--direction forward --scale 1.2
--direction forward --view 0.5 0.6 0.75
--direction forward --move 3
--direction forward --scale 1.2 --passes 4
```

```bash
reader-v5 batch settings.txt --folder tries --keep --tifxyz my_segment/ --zarr https://.../scan.zarr --ckpt reader-v5.pt
```

- `tries/` gets the maps, numbered like the lines, and `sheet.png`, all of them small with their settings below. You choose.
- The model loads once per call, and the lines share the downloaded pieces of the scan and the readings they have in common. The maps are
  the ones the single commands give, in much less time.
- Look, add lines at the end of the file and run the same command again: only the new lines are read. It also goes on after an
  interruption. One batch at a time can work in a folder.
- `--keep` leaves the downloaded pieces and the finished readings in `tries/work` for the next call. Leave it out of the last one to get
  the space back.
- For many sheets put `--tifxyz` (and `--zarr`, or `--sv`) in each line instead. Keep sheets that lie close together on lines that follow
  each other: a piece of the scan stays until the sheet after it is read, so neighbours download it once. Without `--keep` the pieces of
  three sheets at most are on disk.
- A map is made again when one of its files is missing or was changed, or when the mesh, the checkpoint, the reader itself or the scan has changed. On a
  local scan that means the size or the time of the chunks under the sheet, so a chunk replaced by one with the same size and time is not
  noticed. Online, only the files that describe the scan (`.zarray`, `.zattrs`, `zarr.json`) are asked for their ETag and date: **a chunk
  replaced on the server while these files stay the same is not noticed.** Use a new `--folder` then. If the server does not answer, refuses
  one of them or gives no ETag and no date, nothing kept from that scan is used and its lines are read again at every call.
- `--move 3` reads the mesh moved by 3 voxels along its normal, for step 5.
- A line cannot read a mesh that another line writes with `--refine-tifxyz`. Use two calls, each with its own file of lines.

A good final run on an 8 to 9.4 µm scan:

```bash
reader-v5 read-tifxyz --tifxyz my_segment/ --zarr https://.../scan.zarr --ckpt reader-v5.pt --out best.png \
  --direction forward --scale 1.2 --passes 4
```

And on a 2.4 µm scan:

```bash
reader-v5 read-tifxyz --tifxyz my_segment/ --zarr https://.../scan.zarr --ckpt reader-v5.pt --out best.png \
  --direction forward --level 1 --scale 0.625 --view 1 1.5 --passes 4
```

### Use it from Python

`load_reader("reader-v5.pt", device)` gives the plain PyTorch network in float32, which can be trained further after `.train()`.
`load_reader("reader-v5.pt", "cuda", fast=True)` is what the commands use: it swaps in the faster kernels and half precision, and that
model only reads.

Tables for every test page and the settings of the pictures are in [BENCHMARKS.md](BENCHMARKS.md).

## Training data

The Reader V3 corpus, hand labels from [HercuLabels](https://github.com/Dreamskid/herculabels) by Jeff Chen (PHerc0009B, 0139,
0500P2, 0814, 0846A) and [vincentl065's ink labels](https://huggingface.co/datasets/vincentl065/herculaneum-ink-labels). An
earlier training stage also used part of [Expanded9](https://huggingface.co/datasets/paranke/vesuvius-expanded9-training-data) by
paranke.

Never used in training: PHerc0332, 0841, 0846B, 0306B, 1447, 1756p, 0211 and Paris 3.

Some of these labels are not allowed for the 3D Ink Detection Prize, so V5 and its maps can't be used as is to train a model for it.
The network itself is free to use there: retrain it from scratch on labels that are allowed.

## Licence and credits

Code MIT. Weights CC BY-NC 4.0, because part of the training labels carry that licence. Scans from the Vesuvius Challenge open
data (CC BY-NC 4.0). The PHerc1447 pages in the tables use surfaces from
[Youssef Nader's 1447 set](https://huggingface.co/datasets/YoussefMoNader/ink-8um-pherc1447-surfaces).

The sampler that fetches each chunk of the scan once is by Ricardo Macêdo, from [sheetstream](https://github.com/ricardokraft11/sheetstream)
(MIT, see [LICENSE-sheetstream](LICENSE-sheetstream)).

Author: Domenico Russo.
