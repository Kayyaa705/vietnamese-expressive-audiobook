try {
    $word = [System.Runtime.InteropServices.Marshal]::GetActiveObject("Word.Application")
    Write-Host "Success getting Word.Application"
    Write-Host "Documents count: " $word.Documents.Count
    foreach ($doc in $word.Documents) {
        Write-Host "Doc Name: " $doc.Name
        Write-Host "Doc FullName: " $doc.FullName
    }
} catch {
    Write-Host "Error: " $_.Exception.Message
}

