param([string]$Path = "Praktikum_KMeans_Roblox.xlsx")

$full = (Resolve-Path $Path).Path
$xl = New-Object -ComObject Excel.Application
$xl.Visible = $false
$xl.DisplayAlerts = $false
$xl.AskToUpdateLinks = $false
$wb = $xl.Workbooks.Open($full)
$xl.CalculateFullRebuild()
$wb.Save()
Write-Output ("SAVED " + $wb.Worksheets.Count + " sheet")
$wb.Close($false)
$xl.Quit()
[System.Runtime.InteropServices.Marshal]::ReleaseComObject($xl) | Out-Null
