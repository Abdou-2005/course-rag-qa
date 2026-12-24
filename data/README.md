# Course material goes here

Put PDF slides or textbook pages in this folder, then run `python -m course_rag index data/`.
Everything here except this file is git-ignored, so copyrighted slides are never published.

`python -m course_rag sample` downloads the demo source into this folder:

> *Calculus Volume 1* by Gilbert Strang and Edwin "Jed" Herman, OpenStax, © 2018 Rice University,
> licensed under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
> Download for free at <https://openstax.org/details/books/calculus-volume-1>.

The demo uses the 2018 PDF build on purpose: it stores formulas as text. In the current build they
are drawings, so a text extractor finds only blanks where the formulas should be.
