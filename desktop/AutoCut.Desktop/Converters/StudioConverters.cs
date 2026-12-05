using System.Globalization;
using Avalonia.Data.Converters;
using Avalonia.Media;
using AutoCut.Core.Models;
using AutoCut.Desktop.Localization;

namespace AutoCut.Desktop.Converters;

public sealed class KindToBrushConverter : IValueConverter
{
    public static readonly IBrush StageBrush = new SolidColorBrush(Color.Parse("#3B82F6"));
    public static readonly IBrush EncoreBrush = new SolidColorBrush(Color.Parse("#10B981"));
    public static readonly IBrush McBrush = new SolidColorBrush(Color.Parse("#14B8A6"));
    public static readonly IBrush AwardBrush = new SolidColorBrush(Color.Parse("#F59E0B"));
    public static readonly IBrush AdBrush = new SolidColorBrush(Color.Parse("#EF4444"));
    public static readonly IBrush OtherBrush = new SolidColorBrush(Color.Parse("#64748B"));

    public static IBrush Resolve(string? kind) => (kind ?? "").Trim().ToLowerInvariant() switch
    {
        "stage" => StageBrush,
        "encore" => EncoreBrush,
        "mc" or "interview" => McBrush,
        "award" => AwardBrush,
        "ad" => AdBrush,
        _ => OtherBrush
    };

    public object? Convert(object? value, Type targetType, object? parameter, CultureInfo culture)
        => Resolve(value as string);

    public object? ConvertBack(object? value, Type targetType, object? parameter, CultureInfo culture)
        => throw new NotSupportedException();
}

public sealed class TaskStatusToBrushConverter : IValueConverter
{
    public static readonly IBrush CompletedBrush = new SolidColorBrush(Color.Parse("#10B981"));
    public static readonly IBrush RunningBrush = new SolidColorBrush(Color.Parse("#2F81F7"));
    public static readonly IBrush QueuedBrush = new SolidColorBrush(Color.Parse("#64748B"));
    public static readonly IBrush FailedBrush = new SolidColorBrush(Color.Parse("#EF4444"));
    public static readonly IBrush WarnBrush = new SolidColorBrush(Color.Parse("#F59E0B"));

    public object? Convert(object? value, Type targetType, object? parameter, CultureInfo culture)
    {
        if (value is ExportTaskStatus status)
        {
            return status switch
            {
                ExportTaskStatus.Completed => CompletedBrush,
                ExportTaskStatus.Running => RunningBrush,
                ExportTaskStatus.Failed => FailedBrush,
                ExportTaskStatus.Cancelled or ExportTaskStatus.Interrupted or ExportTaskStatus.PartiallyCompleted => WarnBrush,
                _ => QueuedBrush
            };
        }
        return QueuedBrush;
    }

    public object? ConvertBack(object? value, Type targetType, object? parameter, CultureInfo culture)
        => throw new NotSupportedException();
}

public sealed class StringNotEmptyConverter : IValueConverter
{
    public object? Convert(object? value, Type targetType, object? parameter, CultureInfo culture)
        => !string.IsNullOrWhiteSpace(value as string);

    public object? ConvertBack(object? value, Type targetType, object? parameter, CultureInfo culture)
        => throw new NotSupportedException();
}

public sealed class CollectionCountGtZeroConverter : IValueConverter
{
    public object? Convert(object? value, Type targetType, object? parameter, CultureInfo culture)
        => value switch
        {
            int count => count > 0,
            long l => l > 0,
            double d => double.IsFinite(d) && d > 0,
            System.Collections.ICollection col => col.Count > 0,
            _ => false
        };

    public object? ConvertBack(object? value, Type targetType, object? parameter, CultureInfo culture)
        => throw new NotSupportedException();
}

public sealed class LocalizedCodeConverter : IValueConverter
{
    public object? Convert(object? value, Type targetType, object? parameter, CultureInfo culture)
    {
        var key = value?.ToString();
        if (string.IsNullOrWhiteSpace(key))
            return "";
        var enumKey = $"Enum.{key}";
        var translated = LocalizationService.Instance[enumKey];
        return string.Equals(translated, enumKey, StringComparison.Ordinal) ? key : translated;
    }

    public object? ConvertBack(object? value, Type targetType, object? parameter, CultureInfo culture)
        => throw new NotSupportedException();
}
