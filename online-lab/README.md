# online-lab project outline/specification

a web UI for visually designing the architecture / pipeline of language models
"a visual, node-based language model development environment for designing, training, and testing custom architectures from scratch."

more context from user: "Every part of the model pipeline should be configurable, with reasonable defaults. I'm thinking for the initial page it would just be a sort of blank workspace, and you build out the model beginning from tokenization through ever layer end-to-end"

- Start with zero components and parameters.
- Build from tokenization through output.
- Every component individually configurable.
- Sensible defaults, expandable advanced settings.
- Automatic tensor compatibility validation.
- Live parameter count and memory estimates.
- Support branching, residual connections, recursion and weight sharing.
Core principle: Everything configurable. Nothing mandatory unless mathematically necessary.

Interface
- Top navigation - Project management, Architecture, Training, Inference, Export.
- Left sidebar - Searchable library of draggable components, categorized by input, layers, structure, and output.
- Central workspace - Blank, zoomable canvas for assembling and connecting model components.
- Right sidebar - Context-sensitive configuration panel with editable defaults and advanced settings.
- Bottom status bar - Component count, parameter count, numerical precision, and context length.

Design philosophy
- Scientific brutalism.
- Minimalist white background, black typography, red-orange accents (match the existing colors/aesthetic of the website).
- Modular, drag-and-drop architecture.
- Sensible defaults with granular customization.
- Progressive disclosure of advanced settings.
Core workflow: Start with an empty canvas -> configure tokenization -> construct each layer -> define output -> train -> evaluate -> export.