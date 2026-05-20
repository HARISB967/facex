param(
    [string]$Title = "FaceX Companion",
    [string]$Message = "Hello World!"
)

try {
    # Load WinRT Toast API
    [Windows.UI.Notifications.ToastNotificationManager, Windows.UI.Notifications, ContentType = WindowsRuntime] | Out-Null
    
    # Text-only template: bold title + body text
    # This returns a Windows.Data.Xml.Dom.XmlDocument directly
    $toastXml = [Windows.UI.Notifications.ToastNotificationManager]::GetTemplateContent([Windows.UI.Notifications.ToastTemplateType]::ToastText02)
    
    # Populate elements directly on the XmlDocument object
    $textNodes = $toastXml.GetElementsByTagName("text")
    $textNodes.Item(0).AppendChild($toastXml.CreateTextNode($Title)) | Out-Null
    $textNodes.Item(1).AppendChild($toastXml.CreateTextNode($Message)) | Out-Null
    
    # Create and fire toast using the modified XmlDocument
    $toast = [Windows.UI.Notifications.ToastNotification]::new($toastXml)
    [Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier("FaceX").Show($toast)
} catch {
    Write-Warning "Toast notification failed: $_"
}
