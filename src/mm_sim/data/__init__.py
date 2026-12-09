"""Real-data side of the project (M5): source-agnostic pieces only.

The data source is not chosen yet (docs/ROADMAP.md, "Open decision"), so nothing here
downloads or parses any particular feed. A loader for the chosen source will implement
`book.BookSnapshotLoader`; everything downstream works on validated snapshot DataFrames.
"""
