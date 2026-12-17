# Documentation

This guide states what each form of documentation holds and how it is
written. {doc}`terminology` holds the pulserver conventions (terms, units,
frames, safety language); where the two differ, terminology governs terms and
this guide governs documentation type and register.

## Documentation types

| Type | Question | Register |
| --- | --- | --- |
| API reference | What exactly does this object do? | Terse and exhaustive: semantics, types, units, defaults, returns, with small object-centred examples |
| Explanation | Why does this concept work this way? | Teaches from zero; equations, figures and tables introduced and interpreted |
| User guide | How do I accomplish this task? | Prerequisites, a reliable procedure, non-obvious choices |
| Gallery: Course | Which workflow teaches the core? | Sequential lessons with learning objectives and a task statement; the only place addressing the reader as "you" |
| Gallery: Tours | What does a representative workflow show? | Concise methodological prose; objective and prerequisites; no previous/next links |
| Technical reference | How is the system implemented? | Precise internal models, formats, algorithms and interfaces |
| Developer guide | How is this repository developed? | Contribution procedures, conventions, testing and release processes |

The types link to each other and do not repeat each other. A paragraph that
answers the question of another type moves there or becomes a link. Material
found while simplifying a docstring becomes an explanation page, not a longer
docstring.

## API reference

The reader is a competent MR scientist. Established terms are used directly and
not replaced by a description of what they mean. A public object documents,
where relevant: what it represents, the operation, parameters, returns, shapes
and axes, units, normalization, sign and ordering conventions, a mathematical
definition when it is more precise than prose, restrictions, and the
correspondence with pypulseqpp, the Pulseq specification, PulSeg or the literature. It
does not fill a template.

- A summary line classifies or directly describes the object: "Construct a
  trapezoidal gradient event", not "The workhorse gradient builder".
- Functions and methods take an imperative or declarative verb ("Construct",
  "Return", "Check", "Convert"); classes a noun phrase; properties a noun phrase
  with the unit; a module one line naming its responsibility. A private helper
  has a docstring only for a non-obvious contract, invariant or return
  convention. Names, annotations and parameter names are not restated.
- Every parameter with a default records `default=<repr>`, matching the
  signature; required parameters claim none.
- A parameter entry states semantic meaning, with units and allowed values
  where not obvious from the type.
- Equations specify semantics; derivations go to explanations. Conventions are
  established before an equation uses them.
- Implementation details appear only where they change observable behaviour,
  numerics or correct use, and never replace the definition.
- Background theory is a sentence and a link.
- Notes carry what affects interpretation and fits neither Parameters nor
  Returns.
- Every public object has a NumPy docstring with Parameters, Returns and Examples
  sections, and every public name carries its examples as doctests.
- Docstring examples are short, use the public namespace (`import pulserver`,
  `import pypulseqpp as pp`), a small deterministic input, and print the returned value itself: the
  indices and the values they select, the offsets and their origin, the entries
  of a mask. They add information beyond the signature.

## Gallery

A script exists because running it shows something scientifically or
computationally useful. These do not qualify: API demonstrations, constructor
catalogues, conceptual introductions with incidental code, command-line or
installation material, and configurations whose only result is that they run.

Each script states an objective, addresses one question, holds every parameter
not under study fixed, and ends in an observable outcome: a comparison, a
measured trade-off, an inspectable trajectory, a feasibility boundary. Titles
name the concept, not the interface. Few strong examples are preferred to
coverage.

Prose states consequential choices, conventions and the reading of each
result; routine execution is not narrated ("First, we import...", "Now let's
create the operator"). Theory is limited to what the script needs, and exhaustive
API semantics are linked. Code comments explain a non-obvious numerical choice,
not the next line. Interpret results conservatively; do not generalise one
configuration to a performance claim.

**Course.** The shortest coherent path that gives a new user the framework's
core mental model and enough practical competence to work independently: a
scan from protocol to image, the three plugin hooks, an `evaluate()` that
designs one repetition, the checks and the scanner representation, a
reconstruction plugin and its per-readout processing. A lesson belongs when that
competence depends on it. Each lesson has a short introduction, learning
objectives, one sentence relating it to the previous and next lesson, a
take-home list and a task statement. Pedagogical transitions are allowed;
templated scaffolding ("The scope of this notebook is...", an outline repeating
the headings) is not.

**Tours.** Useful applications, advanced branches or specialised workflows that
are not necessary for core competence. A Tour opens with its objective and a
**Prerequisites** line naming the lessons it assumes, and has no previous/next
links.

**Mechanics.**

- A figure takes typography, resolution, layout engine and colours from
  `docs/figure_style.py`; a script sets no font size, DPI or `rcParams`. A
  static diagram is a light and a dark SVG drawn by `scripts/make_artwork.py`
  and shown with `only-light` and `only-dark`.
- A legend sits outside the axes it describes; one legend for several panels
  belongs to the figure (`layout="constrained"`, `fig.legend(loc="outside upper
  center")`).
- Plotting helpers are called with their automatic choices. A poor automatic
  figure is fixed in the helper.
- A traversal figure is derived from what the implementation records, not from
  an idealised ordering. A figure of a check uses the check's own computation;
  when the interface returns too little, extend the interface.
- Where sampling or ordering is part of understanding an object, it belongs in
  that object's example.
- Each gallery category has a landing page with a table of its pages; the
  sidebar reaches an example from that table, not from a thumbnail wall.
- Every example page carries an Open in Colab badge, inserted by
  `docs/colab.py`; a section importing more than the common packages lists
  them in `SECTION_PACKAGES`.
- `docs/examples/index.md` carries a Course table and a Tours table, which
  `tests/test_docs.py` holds to the gallery.

## Explanation

An explanation teaches one concept from zero, in as much depth as the derivation needs; it is the one type that may be long. The layout follows the mri-nufft explanations. The index page introduces the section and groups its topics in reading order. A page, in order:

1. **Title** naming the concept, as a textbook would: "Extended phase graphs", not "How EPG works".
1. **TL;DR**, a `{admonition} TL;DR` with `:class: tldr`, three or four bullets stating the page's results as plain facts.
2. **Opening**, two to four sentences: the physical or numerical problem and what the page derives. Terms are defined before first use.
3. **Sections in teaching order**: the physical picture, the definitions and notation, the model with its equations, a worked example small enough to follow by hand, extensions and limits, and the package's conventions (axes, units, signs, ranges). Every heading names a concept.
4. **Equations** in `$$` blocks, each followed by `where:` and a bullet list defining every symbol with its unit.
5. **Figures**, one per idea, as a light and a dark pair, with a caption that states what to see.
6. **Related material**: link to the relevant software documentation, API, technical reference and course material, in the text or a concise closing paragraph. Use a note or tip only when it adds information.
7. **References** when publications are cited: author–year citations in the text and a short bibliography at the end of the page, with DOI links where available.

Third person, present tense; no "you", no signpost sentences. A derivation lives on one page only: the gallery shows use, the API states the contract, the explanation states the reason. A page that grows a second concept is split. Implementation details, file layouts and tolerances go to `docs/technical-reference/`; the code and tests behind each explained behaviour are in `docs/developer-guide/test-coverage.md`, and `tests/test_docs.py` checks that every test it cites exists.

## Prose

These rules apply to every type.

- Complete declarative sentences with established terminology, used
  consistently; no stylistic synonyms and no relative clause where a noun
  exists ("gradient moment", not "what the gradient accumulates").
- No personification. Sequences, parameters, waveforms and files do not want,
  ask, know, decide or refuse. A figurative verb (*buys*, *pays*, *holds*,
  *carries*, *walks*, *plays*, *asks*, *sits*, *spends*) is replaced by the
  relationship it stands for, unless it has its established technical meaning
  (an amplifier drives a load).
- State a relationship with ordinary causal and comparative constructions
  ("halving the grid spacing reduces the error by a factor of four"). Use
  several sentences where one would carry several relationships.
- A requirement is mathematical or algorithmic, not narration: "the echo time
  is defined from the pulse centre, so the readout takes the pulse", not "the
  readout is handed the pulse so it can measure the echo time".
- No metaphors, taglines, enthusiasm, rhetorical questions, conversational
  transitions, motivational filler, repeated previews or recaps, "we" narrating
  execution, or filler ("simply", "just", "basically", "under the hood").
- No cleft constructions that defer the subject ("X is what Y does", "it is X
  that determines Y"), no "Reach for X" or "Think of X as", no commentary on the
  document ("note that", "as we will see").
- Second person appears only in the instructions of Course lessons: not in the
  README, user guide, Tours or explanations.
- A replacement must not substitute a milder version of the construction it
  removes. A sentence that draws attention to its wording is rewritten.
- Headings, page titles included, are noun phrases naming the concept, as in a
  textbook or methods paper: "Residual norm as a convergence criterion", not
  "What a residual really tells you". Sibling headings are phrased comparably.
  Course lesson titles keep the lesson voice ("Your first gradient echo"); the
  README keeps "How it works", "Learn more" and "How to cite".

Units, shapes, axes, normalization, coordinate systems, signs and orderings are
part of the interface and are stated, not inferred from names. Where internal
and external representations differ, the difference is stated. Mathematical
notation is conventional, symbols are defined before use, and rendered
mathematics is used where it is more precise than prose.

Claims are separated by status: established by the implementation, a
mathematical property, an empirical observation, a literature claim, an
assumption, a recommendation. Non-trivial external claims cite primary
literature or a specification. An estimate is not called a measurement and a
limited check is not called a guarantee. A measured constant that is not
guaranteed across releases or hardware is not printed: the page names the
symbol and where it comes from, and the build supplies the number.

## Technical reference and developer documentation

The pages under `docs/technical-reference/` hold the implementation design
read by interpreter authors and maintainers: file layouts, tolerances, wire
formats and algorithms. They may discuss architecture and abstractions directly,
with the same terminology and register, and give the rationale of a current
constraint. The developer guide contains contribution procedures, coding and
documentation conventions, testing, continuous integration and release processes.
The README and documentation homepage are separate project and documentation
entry points. Abandoned alternatives and change history belong in the issue
tracker, release notes or the repository history.

## Editing

Maintenance is semantic editing, not rewriting. Identify the type and purpose,
establish the behaviour from the implementation, tests and specifications,
preserve technically useful material, correct terminology, and remove
inappropriate prose rather than replacing it with synonyms. Published prose is
not evidence. Documentation that is already precise is not reworded. When the
documentation and the implementation disagree, establish the intended
behaviour first.

A rendered build is reviewed before a change is called complete: build the
documentation, run the doctests, the executed examples and the documentation
tests, and inspect the pages, equations, figures, links and sidebar. A
successful build shows only that the pages render.

## Review checklist

- Is the content in the right type, stated once, and linked elsewhere?
- Is the terminology conventional and consistent, and the heading a concept
  name?
- Are units, frames and conventions explicit?
- API: is the object defined directly, with defaults matching the signature and
  an example that adds information?
- Gallery: is there a stated objective and an observable outcome, with
  parameters not under study held fixed?
- Course and Tours: does a Course lesson state its objectives and follow the
  previous one; does a Tour state its objective and prerequisites?
- Explanation: does it follow the layout, define every symbol and carry a
  worked example?
- Is anything personified, narrated, promotional or worded to be noticed?
- Would removing a sentence lose scientific, API or procedural information?

When accessibility and terminology conflict, keep the standard terminology and
explain it better.
