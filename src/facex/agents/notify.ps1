param (
    [string]$Title = "FaceX Companion",
    [string]$Message = "Hello from FaceX!"
)

# Standard balloon tip notification
[void] [System.Reflection.Assembly]::LoadWithPartialName('System.Windows.Forms')
$notification = New-Object System.Windows.Forms.NotifyIcon
$notification.Icon = [System.Drawing.SystemIcons]::Information
$notification.BalloonTipIcon = 'Info'
$notification.BalloonTipTitle = $Title
$notification.BalloonTipText = $Message
$notification.Visible = $true
$notification.ShowBalloonTip(5000)

# Sleep for a moment so the icon registers and balloon displays
Start-Sleep -Milliseconds 500
$notification.Dispose()
