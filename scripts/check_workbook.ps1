param([string]$Path = "Praktikum_KMeans_Roblox.xlsx")

$full = (Resolve-Path $Path).Path
$xl = New-Object -ComObject Excel.Application
$xl.Visible = $false
$xl.DisplayAlerts = $false
$xl.AskToUpdateLinks = $false
$wb = $xl.Workbooks.Open($full, 0, $true)
$xl.CalculateFullRebuild()

$kodeError = @(
    -2146826281, -2146826246, -2146826259, -2146826252,
    -2146826288, -2146826265, -2146826273
)

$totalError = 0
foreach ($ws in $wb.Worksheets) {
    $rng = $ws.UsedRange
    $vals = $rng.Value2
    if ($null -eq $vals) { continue }
    if ($vals -isnot [System.Array]) { continue }
    $r1 = $vals.GetLowerBound(0); $r2 = $vals.GetUpperBound(0)
    $c1 = $vals.GetLowerBound(1); $c2 = $vals.GetUpperBound(1)
    for ($i = $r1; $i -le $r2; $i++) {
        for ($j = $c1; $j -le $c2; $j++) {
            $v = $vals[$i, $j]
            $bad = $false
            if ($v -is [string] -and $v.StartsWith("#")) { $bad = $true }
            if ($kodeError -contains $v) { $bad = $true }
            if ($bad) {
                $totalError++
                if ($totalError -le 30) {
                    Write-Output ("ERROR " + $ws.Name + " " + $rng.Cells($i - $r1 + 1, $j - $c1 + 1).Address(0, 0) + " = " + $v)
                }
            }
        }
    }
}
Write-Output ("TOTAL_ERROR=" + $totalError)

$area = @(
    @("00. Ringkasan", 5, 40, 1, 6),
    @("02. Persiapan Data", 4, 14, 1, 6),
    @("04. Preprocessing", 4, 20, 1, 17),
    @("05. Menentukan K", 4, 10, 1, 6),
    @("06. Iterasi K-Means", 4, 20, 1, 4),
    @("07. Hasil Clustering", 4, 8, 1, 15),
    @("08. Evaluasi Model", 4, 50, 1, 9),
    @("09. Profil Klaster", 4, 24, 1, 9),
    @("10. Centroid Akhir", 3, 12, 1, 7),
    @("11. Contoh Perhitungan", 3, 40, 1, 8)
)

foreach ($a in $area) {
    $ws = $wb.Worksheets.Item($a[0])
    for ($r = $a[1]; $r -le $a[2]; $r++) {
        for ($c = $a[3]; $c -le $a[4]; $c++) {
            $v = $ws.Cells.Item($r, $c).Value2
            if ($null -ne $v -and "$v" -ne "") {
                $alamat = $ws.Cells.Item($r, $c).Address(0, 0)
                Write-Output ($ws.Name + "!" + $alamat + " = " + $v)
            }
        }
    }
}

$wb.Close($false)
$xl.Quit()
[System.Runtime.InteropServices.Marshal]::ReleaseComObject($xl) | Out-Null
