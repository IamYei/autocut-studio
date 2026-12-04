using CommunityToolkit.Mvvm.ComponentModel;
using AutoCut.Core.Edition;
using AutoCut.Desktop.Localization;

namespace AutoCut.Desktop.ViewModels;

public abstract class ViewModelBase : ObservableObject
{
    public LocalizationService Loc => LocalizationService.Instance;
    public EditionProfile Edition => EditionProfile.Current;
}
