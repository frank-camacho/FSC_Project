function pasm {
    param(
        [Parameter(Mandatory=$true, Position=0)][string]$In,
        [int]$Steps = 0,
        [switch]$Realtime,
        [int]$PrintEvery = 200
    )
    $argsList = @("phantasm_run.py","--in",$In,"--steps",$Steps,"--print-every",$PrintEvery)
    if ($Realtime) { $argsList += "--realtime" }
    python @argsList
}
