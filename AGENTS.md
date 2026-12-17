# pulserver — agent instructions

`SKILLS.md` indexes the skills under `.claude/skills/`: the procedures for
building and testing the package and for writing documentation. This page
states the rules; a skill states how a recurring task is carried out under
them.

## What this package is

Orchestrator for MR acquisitions: sequence design, scanner preparation and
reconstruction.

Pulserver sits on top of three engines it does not reimplement: sequence
design is [`pypulseqpp`](https://github.com/pulserver/pypulseqpp), the
reconstruction engine is [`bartorch`](https://github.com/mcencini/bartorch) and
the spin simulation engine is [`blochsim`](https://github.com/pulserver/blochsim).
Vendor-specific playout and data conversion live in the scanner-side
interpreters; they call pulserver's public API and carry no sequence or
reconstruction logic of their own. Code that belongs to an engine goes
upstream into that engine, not into a copy here. The virtual scanner, which
stands in for a scanner and its interpreter, is pulserver's own. Its Fourier
engine plays the IR cache on a phantom with blochsim for the spin physics and
bartorch for every transform (`bartorch.fft`, `bartorch.linop.NUFFT`); neither
engine reads the cache.

## Rule 1: use bartorch and blochsim, never reimplement them

Before writing any numerical routine (an FFT, a solver, an encoding operator,
a NUFFT, coil compression, coil maps, GRAPPA or SPIRiT, partial Fourier,
wavelets, a Bloch or EPG simulation, a dictionary or subspace, a fit), search
the bartorch and blochsim APIs and call what is there:

```bash
python -c "import bartorch.tools as m; print(m.__all__)"   # also bartorch, .linop, .apps, .optim, .priors, .nlop
python -c "import blochsim as m; print(m.__all__)"         # also .simulators, .estimators, .optim, .trains
```

- BART runs only through bartorch's Python API (`bartorch.tools`,
  `bartorch.apps`, `bartorch.linop`, ...). Never call the `bart` binary through
  `subprocess`, `os.system` or a shell.
- When something is missing, add it to bartorch or blochsim in a pull request
  there and call it from here. Do not write a local version meanwhile.
- Every report names the bartorch and blochsim calls the work used.

### Where each need lives

`import bartorch as bt`, `import blochsim as bs`. If a name below does not
resolve, the installed API is right and this table is wrong: fix the table.

| Need | Call |
|---|---|
| Centred FFT / IFFT | `bt.fft(x, axes)`, `bt.ifft(x, axes)` (`unitary=True` for orthonormal); operator `bt.linop.FFT(shape, axes)`; `bt.fftmod` |
| NUFFT | `bt.nufft`, `bt.nufft_adjoint`, `bt.linop.NUFFT(traj, image_shape)`; density `bt.estimate_density` |
| Non-Cartesian onto the grid | `bt.tools.igrog(kspace, traj, shape, calib)`, then `bt.linop.CartesianSense` |
| SENSE encoding | `bt.linop.CartesianSense(maps, image_shape, pattern)`, `bt.linop.NoncartesianSense`, `bt.linop.WaveSense` |
| Off-resonance in the model | `bt.linop.FieldCorrected(encoding, field_map, readout_time, method="svd")`; field from phase `bt.correct.field_map_from_phase` |
| CG and other solvers | `bt.optim.cg(y, A, lambda_, maxiter=n)`; `bt.optim.fista(y, A, term, maxiter=n)`, `bt.optim.admm`, `ist`, `pridu`, `pocs`; step size `bt.optim.maxeigen` |
| Regularised SENSE (PICS) | `bt.apps.pics(kspace, maps, regularizers=[...])` with `bt.priors.Wavelet`, `TotalVariation`, `TotalGeneralizedVariation`, `LocallyLowRank`; `bt.apps.pocsense` |
| Noise prewhitening | `bt.tools.whiten(kspace, noise)` |
| Coil compression (SVD / geometric) | `bt.tools.cc(calib, channels=8, matrix=True, geometric=True)` for the matrix, `bt.tools.ccapply(kspace, matrix, channels=8, geometric=True)` to apply it (`svd=True` for SVD) |
| Field-of-view rejection before compression | `bt.tools.rovir_fov(kspace, traj, coils)` (non-Cartesian), `bt.tools.rovir` |
| Coil maps | `bt.apps.nlinv_maps(kspace, traj, size=24)` (default choice), `bt.tools.nlinv`; ESPIRiT `bt.tools.ecalib`; Walsh `bt.tools.walsh` |
| Coil combination | `bt.rss(x, axes)` |
| GRAPPA / SPIRiT / slice GRAPPA | `bt.tools.spirit_kernel`, `bt.linop.spirit_consistency`, `bt.tools.slice_grappa_kernel`, `bt.tools.slice_grappa`, `bt.tools.calmat` |
| Partial Fourier | `bt.apps.partial_fourier(image, sampled)` (homodyne), `bt.tools.homodyne`; POCS through `bt.optim.pocs` |
| Wavelets | `bt.fwt`, `bt.iwt` |
| EPI corrections | `bt.correct.estimate_epi_phase`, `bt.correct.estimate_epi_echo_phase`, `bt.correct.epi_ramp_operator`, `bt.correct.correct_susceptibility` |
| Shift and registration | `bt.tools.estimate_shift`, `bt.tools.fovshift`, `bt.tools.register_affine`, `bt.tools.register_nonrigid`, `bt.tools.warp` |
| Image metrics | `bt.tools.nrmse`, `bt.tools.ssim`, `bt.tools.psnr`, `bt.tools.mse` |
| Model-based reconstruction | `bt.apps.moba`, `bt.apps.mobafit`, `bt.nlop.*`, `bt.nlop.irgnm` |
| Closed-form and EPG signals | `bs.simulate` |
| Sequence models | `bs.simulators.SPGRSimulator`, `FSESimulator`, `MPRAGESimulator`, `MOLLISimulator`, ...; any sequence through `bs.Simulator.from_pulseq` / `from_description` |
| Derivatives of a signal | `Simulator.jacobian(diff, **tissue)` (autograd; never finite differences) |
| RF pulse rotation | `bs.sequence.compose_spinor(drive, turn_z)` (Cayley-Klein pair) |
| Temporal subspace | `bs.Subspace.fit(signals, rank)`, then `.project`, `.expand` |
| Dictionary matching | `bs.estimators.DictionaryMatcher(acquisition, ...)` |
| Parameter estimation (PERK) | `bs.estimators.PERK(acquisition, ...)`; one unknown from a monotonic curve `bs.estimators.LookupTable` |
| Signal model in a reconstruction | `bs.ModelOperator(acquisition, *unknown)` |
| Cramér-Rao bound, sequence design | `bs.optim.crlb(jacobian, noise_variance=...)`, `bs.optim.SequenceDesign` |
| Refocusing trains | `bs.trains.prescribed_flips` |

## Build and test

```bash
pip install -e .[dev,doc]
bash scripts/format_and_lint.sh   # rewrites in place; --check to verify only
pytest -q
bash scripts/build_docs.sh        # Sphinx; warnings are errors
```

The install compiles `pulserver._ext` and needs a C and C++ compiler and CMake.
`src/c/` is ANSI C (C89): the build compiles it with `-std=c90
-pedantic-errors`, as the scanner builds it, so a C99 construct fails here
before it reaches the interpreter.

`pulserver._ext` is compiled at install and does not follow a branch. After
switching to one that touches `src/cpp/` or `src/c/`, reinstall, or the tests
run against the other branch's build and fail somewhere unrelated.

Build and test steps are mandatory before reporting a change complete. Run them
and report the exact output; do not assume success.

The default branch is `main`; pull requests target it.

## Layout

| Path | Purpose |
|---|---|
| `src/pulserver/design/` | `SequencePlugin`: a function returning sequences, bound to the scanner protocol |
| `src/pulserver/protocol/` | Protocol parameters and the text blocks that carry them to the interpreter |
| `src/pulserver/host/` | The design calls, the `pulserver design` command and its warm server, and the design store |
| `src/pulserver/ir/` | Conversion of a `NextSequence` chain into the IR cache |
| `src/pulserver/proxy/` | Reconstruction proxy: design lookup, MRD enrichment, workers, queue |
| `src/pulserver/recon/` | Reconstruction plugin contract and the runtime that drives it over MRD |
| `src/pulserver/mrd/` | MRD acquisitions, header entries, images and readout tables |
| `src/pulserver/validate/` | Checking a sequence against a recording of a machine playing it, or against its own cache |
| `src/pulserver/virtual/` | The virtual scanner: the cache played on a phantom's tissue by the Fourier engine, the scan clock, the console and the raw-data client |
| `src/cpp/` | The extension `pulserver._ext`: the IR passes in `ir/` and the Fourier engine's timeline in `fourier/` |
| `src/c/` | The C89 library a scanner links: cache reader and writer, accessors, protocol |
| `tests/` | pytest suite; `plugins/` and `recon_plugins/` are the plugin files the services load in tests |
| `gallery/` | sphinx-gallery example scripts, one directory per section, executed when the pages are built |
| `docs/` | Sphinx sources, in sidebar order: `user-guide/`, `examples/` (the gallery's landing pages), `explanations/`, `api/`, `technical-reference/`, `developer-guide/`, `misc/`; `api_objects.py` writes the API stubs, `figure_style.py` is the figure style |
| `scripts/make_artwork.py` | Draws the logo, the mark and the static figures under `docs/_static/`, each as a light and a dark SVG |

## The scanner IR, and where each half of it lives

A sequence becomes the binary cache a scanner plays in three steps, and the
language each is written in is a consequence of who runs it.

`pypulseqpp` reads the `.seq` file, text or binary. No C or C++ here parses
one, so there is one reader of the format and it is the engine's.

`src/cpp/ir/` segments what it read: event deduplication, the repeating unit,
the virtual segments, the execution stream and the label table, fed the
libraries a `pypulseqpp.Sequence` holds. It is C++ because only the host runs
it.

`src/c/` is what a scanner links: the cache writer and reader, the accessors
a playout walks the loaded collection with, and the protocol transfer. It
stays C89 for that reason alone, and it has to stay complete on its own —
`tests/test_ir.py` compiles every `.c` under it as the scanner does, 32-bit
and vendor-tagged, and reads back a cache written here.

So a pass that runs on the host belongs in `src/cpp/ir/`, and nothing in
`src/c/` may call one. Safety checks are `pypulseqpp.safety`'s, and sequence
analysis that belongs to an engine goes upstream rather than into a copy here.

## Plugin evaluate(): one repetition, never the scan

A console calls `SequencePlugin.evaluate` on every edit of a protocol and
waits for it, so an evaluation takes a few tens of milliseconds whatever the
prescription. It designs one repetition (one TR, one shot of one slice group,
one echo train, one inversion shot) through the app with reducing arguments,
or builds from the modules only the blocks a reported value needs, and counts
the rest from the sequence function's own rules: scan time, TR and TE, the RF
and gradient layouts and every prescan scale analytically. It never calls the
app at the full prescription, never designs the whole scan, and never designs
a prescan over every slice, partition or frame.

`tests/test_zoo_evaluation.py` holds this for every shipped plugin: an
evaluation builds as many blocks however many slices and frames are
prescribed, and states the values, the scan time and the layouts of the
generated chain. A new plugin joins both.

## Sequence assembly: events designed once

A plugin's sequence function designs every RF pulse, gradient and ADC event,
and every pypulseqpp module, before its acquisition loop, once per physically
distinct variant. The loop plays them: it scales gradient amplitudes
(`scale_grad`), sets RF and ADC phase and frequency offsets, and adds delays,
rotations and labels; it calls no `make_*` factory that designs an RF,
gradient or ADC event and constructs no module, directly or through a helper.
Course lessons follow the same rule. `tests/test_zoo_events_once.py` holds
every shipped plugin to it.

## Tests

pytest with plain functions and fixtures — never `unittest.TestCase`. A test
name states the invariant it protects, so a failure reads as a sentence.

Anything numerical that can run on CPU and CUDA is parametrised over both, and
the CUDA leg skips when no device is present or blochsim or bartorch cannot run
on it. A check that passes on one device says nothing about the other. Some CUDA cases fail with a compilation error
from Triton on some machines, independently of any change: confirm a failure
against a clean tree before chasing it.

A test module is not importable as a package where the suite runs, so one
module importing another takes the whole suite down on every platform. A helper
two modules share goes in `tests/conftest.py`.

## Comments

Write for someone reading the code as it is now, who has no memory of any
earlier version of it. **Never** write text whose subject is the history of the
code. Banned in comments, docstrings and prose alike:

- "used to", "was once", "no longer", "previously", "now that", "this replaces",
  "the old X", "before the fix"
- justifying the present shape by contrast with a shape that is gone
- naming a bug that has been fixed, or the session that fixed it
- restating what the code plainly says

A comment earns its place only by explaining a non-obvious algorithm or a
choice a reader would otherwise undo — and even then, prefer a well-named
function or a test whose name states the invariant, because those cannot go
stale silently. When tempted to explain *why not the other way*, write a test.
Put implementation comments next to the implementation they explain.

Stale comments are actively harmful. Deleting an outdated comment is always
correct; rewriting one to describe the change is not.

## Docstrings

The goal is **human readability**: documentation optimised for a developer
reading and navigating the code. LLM readability is welcome only where it
follows from precise, concise documentation; never make a docstring longer or
more explanatory for the sake of an LLM.

Docstrings are NumPy style.

Before writing or changing a docstring, read the implementation, its callers
and its tests, and the native code behind it when there is any. Never carry
behaviour over from an existing docstring the implementation contradicts, and
never resolve an ambiguity by making the docstring vague: resolve it from the
code.

1. **High information density.** State what is useful and not already obvious
   from the name, signature, annotations, or a quick reading of the body.
2. **Direct, technical prose** for a reader scanning code. No narrative,
   conversational, literary, tutorial, anthropomorphic or essay style.
3. **No reasoning dumps.** Do not explain how the implementation arrives at its
   result unless that reasoning is an externally important invariant or design
   constraint.
4. **Preserve non-obvious semantics**, when they apply:
   - coordinate and reference frames;
   - physical units;
   - composition and application order;
   - invariants and state transitions;
   - externally visible side effects;
   - non-obvious return conventions, such as returning `None` instead of
     allocating an empty result;
   - assumptions callers must satisfy;
   - behaviour a maintainer could easily break;
   - surprising but intentional behaviour;
   - compatibility or architectural constraints that materially affect use of
     the API.
5. **No redundancy.** Do not restate parameter names in prose, types the
   annotations already give (unless the convention requires them),
   implementation steps visible below the docstring, trivial return values,
   obvious attributes, generic phrases such as "helper function for...", or
   internal trivia that affects neither callers nor maintenance.
6. **Separate abstraction levels.** A package or module docstring states its
   purpose in one or a few sentences; it is not an architecture essay or a
   design document. Long architectural rationale belongs in dedicated
   documentation, unless the constraint is needed to use or safely modify the
   module.
7. **Public APIs get useful documentation, not maximum documentation**: a
   concise purpose, plus parameters, returns, exceptions, units, conventions
   or side effects where these add information.
8. **Private helpers get no filler.** A short docstring is justified when the
   contract, invariant, algorithmic assumption, state behaviour or return
   convention is non-obvious. If the name, signature and body already make the
   behaviour clear, write none; remove an existing one that adds nothing.
9. **Class docstrings describe the abstraction.** Document constructor
   parameters and attributes when their semantics matter and are not obvious
   from name and type, not because they exist.
10. **Do not trade precision for brevity.** Two or three sentences stating a
    genuinely non-obvious invariant beat an ambiguous one-liner.

Worth keeping:

- "Prescription orientation is composed after the rotation already attached to
  the block."
- "Translation is expressed in logical coordinates, in metres."
- "The label is sticky: setting it exempts that block and following blocks
  until cleared."
- "Returns None when the sequence never uses this label."
- "This state stores the k-space origin of the current excitation when
  processing the sequence in chunks."

To remove:

- prose that walks through the implementation line by line;
- stories or scenarios where a direct statement of the rule suffices;
- claims such as "which is nearly all of them", and performance commentary
  without a documented contract;
- explanations of elementary operations visible in the implementation;
- the same design justification repeated in every function it affects;
- verbose restatements of argument names and type annotations.

When editing documentation:

- Preserve runtime behaviour, signatures, public API and algorithms. Never
  change behaviour to make a docstring true; make the docstring describe the
  behaviour.
- Do not refactor unrelated code in the same change.
- Fix grammar, spelling, terminology and awkward phrasing in what you touch.
- Keep meaningful existing documentation, even when it needs a full rewrite.
- Prefer deleting redundant prose over replacing it with different redundant
  prose.
- No gratuitous formatting, headings, notes, examples or cross-references.
- No new documentation dependencies or linting tools.

## Documentation audit

When asked to audit documentation, cover every package, module, class, method,
function, property and private helper, not a representative sample. After the
pass:

- search again for unusually long docstrings and inspect each; a long docstring
  must justify its length with genuinely useful semantics;
- search for trivial or filler docstrings on private helpers and remove those
  that add nothing;
- check package and module docstrings for essay-style prose;
- review the complete diff for lost units, frames, composition order,
  invariants, state semantics, side effects and return conventions;
- run the normal tests and checks.

Then report the areas audited, the kinds of problems corrected, any long
docstrings kept and why, and the checks run with their results.

## Documentation

Two documents govern documentation, and both are binding:

- `docs/developer-guide/documentation.md` — the generic guide, shared with
  pypulseqpp. What belongs in each form of documentation and how each is
  written.
- `docs/developer-guide/terminology.md` — the pulserver conventions:
  terminology, register, units, frames, safety language and source-of-truth
  rules.

Read both before creating or substantially modifying documentation. Where they
differ, the terminology page governs terminology and conventions and the
generic guide governs documentation type and register. The docstring rules
above govern docstrings.

| Location | Type | Answers |
|---|---|---|
| `README.md` | Project summary | What is this, and where is the rest? |
| `docs/index.md` | Documentation landing page | Where should a reader start? |
| `docs/user-guide/` | How-to | How do I install, run and extend pulserver? |
| `docs/explanations/` | Conceptual explanation | Why does it work this way? |
| `gallery/` | Executable examples, built into `docs/generated/gallery/`: a course, then Tours | What does a representative acquisition or reconstruction workflow look like? |
| `docs/api/` | Reference | What exactly does this object do? |
| `docs/developer-guide/` | Contributor procedure and conventions | How is this repository developed? |
| `docs/technical-reference/` | Implementation design, read by interpreter authors and maintainers | How is it built, and what does a playout rely on? |
| `docs/misc/` | Licensing, related projects, contributors | |

The prose style of one type is not carried into another. An explanation page
teaches one concept from zero: a TL;DR of three or four bullets under the
title, an opening that states the problem, sections in
teaching order with every equation followed by its symbol list, a worked
example and figures where useful, links to the API and related material, and
an author–year bibliography at the end when publications are cited. Every
heading names a concept; the index groups topics in data-flow order.
`docs/developer-guide/documentation.md` states the layout.
Explanations are conceptual: implementation design, file layouts and tolerances
go to `docs/technical-reference/`; test inventories belong in the developer guide.

The IR is described in PulSeg's vocabulary: *base block*, *virtual segment*,
*segment instance*, *execution stream*. *Repetition* is the period
`pypulseqpp.Sequence.repetition()` reports; "repeating unit" is not used.
`docs/developer-guide/terminology.md` states these terms and what pulserver
adds to PulSeg's model.

The gallery opens with a course, `01-course`, read in order; each lesson has a
short introduction, learning objectives and previous/next continuity. Tours
follow in `02-tours` and stand alone: each opens with its
objective and prerequisites and has no previous/next links. The Course is the
shortest coherent path that gives a new user the framework's core mental model
and enough practical competence to work independently. Tours are useful
applications, advanced branches or specialised workflows that are not
necessary for that core competence. `docs/examples/index.md` carries a Course
table and a Tours table, which `tests/test_docs.py` holds to the gallery.

`tests/test_docs.py` holds every explanation page to that layout: a TL;DR
admonition under the title, no Capabilities list, no second person, related
documentation links and no redundant note or tip boxes; and every gallery script
to a **Learning objectives** list in its
opening.

Figures take their typography, size and layout from `docs/figure_style.py`,
which sphinx-gallery applies before each script: no script sets font sizes,
DPI or the figure's colours, and the colours a script needs are imported from
it. A static figure is a light and a dark SVG drawn by
`scripts/make_artwork.py` and shown with the `only-light` and `only-dark`
classes, not an SVG that follows the reader's operating-system theme.

Mechanics:

- An API page states its subject in one sentence, gives the context a reader
  needs in a paragraph, and lists its objects in `| Object | Description |`
  tables of `{obj}` links under a `currentmodule` directive.
  `docs/api_objects.py` collects those tables into an orphan page that writes
  the per-object stubs into `docs/generated/`, so the stubs stay out of the
  sidebar. `tests/test_docs.py` fails when a name in a subpackage's `__all__`
  is missing from every API page; an object an interpreter calls is listed on
  a Service internals page.
- A gallery script is a `.py` file whose module docstring is the page's title
  and opening; `# %%` starts a text cell, and figure styling and print
  formatting go between `# sphinx_gallery_start_ignore` and
  `# sphinx_gallery_end_ignore`. Every script is executed at build time.
  `gallery/` is flat, one directory per section listed in `GALLERY_SECTIONS`
  in `docs/conf.py`, each with a `README.rst` title above an include of its
  `_gallery_header.md`; the landing page under `docs/examples/` carries a table
  of its examples and a hidden toctree over them, which `tests/test_docs.py`
  checks. A gallery example exists because running it shows something
  scientifically or computationally useful, not to demonstrate an interface;
  a course lesson exists because a new user needs it.
- A runnable example on a user-guide page is a `pycon` doctest, executed by
  `tests/test_docs.py`. One that needs a running service or a data file is a
  plain `python` block.
- The README is included as the landing page; `docs/conf.py` rewrites its
  `raw.githubusercontent.com` image links to `docs/_static/`, and a
  `<picture>` that chooses a variant by the reader's colour scheme into the
  `only-light` and `only-dark` pair the theme switches between.

Verify substantive semantics against the implementation, its tests, pypulseqpp,
the ISMRMRD specification and the primary literature, in that order. Existing
prose is not evidence. After documentation work, build the documentation, run
`tests/test_docs.py`, and inspect the rendered pages and the sidebar.

## Documentation style

The audience is MR scientists. Write in the vocabulary of pulse sequences and
physics, not of software architecture. Never justify a design by describing the
design it replaced.

Do not print a measured constant that is not guaranteed across releases or
hardware. Name the symbol and where it comes from, and let the build supply the
number.
