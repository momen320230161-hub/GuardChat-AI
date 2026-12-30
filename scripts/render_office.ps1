param([ValidateSet('PowerPoint','Word')][string]$Target = 'PowerPoint')
$ErrorActionPreference = 'Stop'
Set-Location (Split-Path -Parent $PSScriptRoot)
$reports = Join-Path (Get-Location) 'results/audit/office'
New-Item -ItemType Directory -Force $reports | Out-Null
if ($Target -eq 'Word') {
    $word = New-Object -ComObject Word.Application
    $word.DisplayAlerts = 0
    try {
        $source = Join-Path $reports 'paper-render-source.docx'
        Copy-Item -LiteralPath 'research/paper/GuardChat_Paper.docx' -Destination $source -Force
        $document = $word.Documents.Open($source, $false, $true)
        try { $document.ExportAsFixedFormat((Join-Path $reports 'paper-native.pdf'), 17) }
        finally { $document.Close(0) }
    } finally {
        if ($word.Documents.Count -eq 0) { $word.Quit(0) }
    }
    return
}
$powerpoint = New-Object -ComObject PowerPoint.Application
try {
    $source = Join-Path $reports 'slides-render-source.pptx'
    Copy-Item -LiteralPath 'presentation/GuardChat_Presentation.pptx' -Destination $source -Force
    $deck = $powerpoint.Presentations.Open($source, -1, 0, 0)
    try { $deck.SaveAs((Join-Path $reports 'slides-native.pdf'), 32) }
    finally { $deck.Close() }
} finally {
    if ($powerpoint.Presentations.Count -eq 0) { $powerpoint.Quit() }
}
