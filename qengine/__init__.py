"""qengine: a small vectorized columnar SQL query engine.

Pipeline: SQL text -> lexer -> parser (AST) -> binder/planner (logical plan)
-> rule-based optimizer -> executor (vectorized batch engine, or a
tuple-at-a-time baseline) -> Result.
"""

__version__ = "0.1.0"
__all__ = ["Database", "Result"]


def __getattr__(name):
    # Imported lazily so that submodules (e.g. the parser) can be used alone.
    if name in ("Database", "Result"):
        from qengine import engine

        return getattr(engine, name)
    raise AttributeError(name)
