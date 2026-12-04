namespace AutoCut.Core.Services;

public sealed class UndoRedoManager<T>
{
    private readonly Stack<T> _undo = new();
    private readonly Stack<T> _redo = new();
    private readonly Func<T, T> _clone;
    private readonly int _maxDepth;

    public UndoRedoManager(Func<T, T> clone, int maxDepth = 100)
    {
        _clone = clone;
        _maxDepth = Math.Max(10, maxDepth);
    }

    public bool CanUndo => _undo.Count > 0;
    public bool CanRedo => _redo.Count > 0;

    public void Record(T currentSnapshot)
    {
        _undo.Push(_clone(currentSnapshot));
        _redo.Clear();
        if (_undo.Count > _maxDepth)
        {
            var trimmed = _undo.Take(_maxDepth).Reverse().ToList();
            _undo.Clear();
            foreach (var item in trimmed)
                _undo.Push(item);
        }
    }

    public T? Undo(T currentSnapshot)
    {
        if (_undo.Count == 0)
            return default;
        _redo.Push(_clone(currentSnapshot));
        return _clone(_undo.Pop());
    }

    public T? Redo(T currentSnapshot)
    {
        if (_redo.Count == 0)
            return default;
        _undo.Push(_clone(currentSnapshot));
        return _clone(_redo.Pop());
    }

    public void Clear()
    {
        _undo.Clear();
        _redo.Clear();
    }
}
