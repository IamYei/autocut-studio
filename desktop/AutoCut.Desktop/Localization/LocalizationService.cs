using System.ComponentModel;
using System.Reflection;
using System.Text.Json;
using AutoCut.Core.Services;

namespace AutoCut.Desktop.Localization;

public sealed record LanguageOption(string Code, string NativeName);

/// <summary>
/// Runtime live multi-language localization service supporting
/// Simplified Chinese (zh-CN), English (en-US), Korean (ko-KR), and Japanese (ja-JP).
/// Bind in AXAML via {Binding Loc[KeyName]}.
/// </summary>
public sealed class LocalizationService : INotifyPropertyChanged
{
    public static IReadOnlyList<LanguageOption> SupportedLanguages { get; } =
    [
        new("zh-CN", "简体中文"),
        new("en-US", "English"),
        new("ko-KR", "한국어"),
        new("ja-JP", "日本語")
    ];

    public static LocalizationService Instance { get; } = new();

    private readonly Dictionary<string, Dictionary<string, string>> _catalogs = new(StringComparer.OrdinalIgnoreCase);
    private string _currentLanguage = "zh-CN";

    public event PropertyChangedEventHandler? PropertyChanged;

    private LocalizationService()
    {
        LoadEmbeddedCatalogs();
    }

    public string CurrentLanguage
    {
        get => _currentLanguage;
        set
        {
            if (string.Equals(_currentLanguage, value, StringComparison.OrdinalIgnoreCase))
                return;
            if (!_catalogs.ContainsKey(value))
                return;
            _currentLanguage = value;
            PropertyChanged?.Invoke(this, new PropertyChangedEventArgs(nameof(CurrentLanguage)));
            PropertyChanged?.Invoke(this, new PropertyChangedEventArgs("Item[]"));
            PropertyChanged?.Invoke(this, new PropertyChangedEventArgs("Item"));
        }
    }

    public string this[string key]
    {
        get
        {
            if (_catalogs.TryGetValue(_currentLanguage, out var active) && active.TryGetValue(key, out var val))
                return val;
            if (_catalogs.TryGetValue("en-US", out var fallback) && fallback.TryGetValue(key, out var enVal))
                return enVal;
            return key;
        }
    }

    public string F(string key, params object[] args)
    {
        try
        {
            return string.Format(this[key], args);
        }
        catch
        {
            return this[key];
        }
    }

    private void LoadEmbeddedCatalogs()
    {
        var asm = Assembly.GetExecutingAssembly();
        foreach (var lang in SupportedLanguages)
        {
            var suffix = $"Strings.{lang.Code}.json";
            var resourceName = asm.GetManifestResourceNames()
                .FirstOrDefault(n => n.EndsWith(suffix, StringComparison.OrdinalIgnoreCase));
            if (resourceName is null)
                continue;
            using var stream = asm.GetManifestResourceStream(resourceName);
            if (stream is null)
                continue;
            var dict = JsonSerializer.Deserialize(stream, AutoCutJsonContext.Default.DictionaryStringString);
            if (dict is not null)
                _catalogs[lang.Code] = dict;
        }
    }
}
