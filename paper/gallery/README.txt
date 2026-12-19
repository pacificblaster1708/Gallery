Gallery | LaTeX project

Upload this project ZIP in Overleaf. Choose main.tex and XeLaTeX. BibTeX reads references.bib.
For a local build, run latexmk -xelatex main.tex or tectonic main.tex.

Editing figures
The default setting in main.tex is \redrawfiguresfalse. This loads selectable vector PDFs from compiled/ for quick editing.
Before editing a drawing, change the setting near the top to \redrawfigurestrue. Edit its file in figures/ and recompile.
Leave that setting true to keep your figure changes visible. The cached PDFs are snapshots, so switching back restores the supplied appearance.
The captions, cross-references, mathematics and tables are in main.tex. All drawing styles are in the preamble.
The first two digits of each figure file match its number in the supplied draft. They are filenames, independent of later TeX renumbering.

Evidence
These illustrations show input data, method diagrams or constructed examples. They do not report model performance.
The original pending result cells are unchanged.
The supplied style is the ICML-style working template already present in this draft. Check the final venue template before submission.

Figure guide
01  01-identity.tex    A record and a category are different things
02  02-archive.tex    Two early pulses can be delayed and exchanged
03  03-latch.tex    A latch turns time into a bit string
04  04-tri.tex    Which delays respect causality?
05  05-projection.tex    Clipping to the archive range
06  06-survive.tex    Dropping candidates across deadlines
07  07-flow.tex    Fitting and using the routing table
08  08-assignment.tex    The least expensive legal wiring
09  09-drive.tex    One spike train, two readouts
10  10-reliability.tex    Three ways to distribute transmission loss
11  11-acquisition.tex    A change of acquisition
12  12-pending.tex    What an observer can infer before a pulse arrives
13  13-rewire.tex    How a wire budget changes the assignment
14  14-offset.tex    Accounting for silent wires
