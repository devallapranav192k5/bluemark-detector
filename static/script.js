const imageInput = document.getElementById('imageInput');
const analyzeBtn = document.getElementById('analyzeBtn');
const detectorForm = document.getElementById('detectorForm');
const resultCard = document.getElementById('resultCard');
const predictionOutput = document.getElementById('predictionOutput');

// UI Elements for Preview
const uploadState = document.getElementById('uploadState');
const previewState = document.getElementById('previewState');
const imagePreview = document.getElementById('imagePreview');
const removeBtn = document.getElementById('removeBtn');

// 1. Listen for file selection
imageInput.addEventListener('change', function(e) {
    const file = e.target.files[0];
    
    if (file) {
        const validTypes = ['image/jpeg', 'image/png', 'image/jpg'];
        if (!validTypes.includes(file.type)) {
            alert("Security Error: Only JPG or PNG images are allowed.");
            resetForm();
            return;
        }

        if (file.size > 5 * 1024 * 1024) {
            alert("File Error: Image exceeds the 5MB size limit.");
            resetForm();
            return;
        }

        const reader = new FileReader();
        reader.onload = function(event) {
            imagePreview.src = event.target.result; 
            uploadState.classList.add('hidden');    
            previewState.classList.remove('hidden'); 
            analyzeBtn.disabled = false;            
        };
        reader.readAsDataURL(file); 
        
    } else {
        resetForm();
    }
});

removeBtn.addEventListener('click', function() {
    resetForm();
});

function resetForm() {
    imageInput.value = '';
    imagePreview.src = '';
    uploadState.classList.remove('hidden');
    previewState.classList.add('hidden');
    analyzeBtn.disabled = true;
    resultCard.classList.add('hidden');
}

// 2. Handle the Form Submission
detectorForm.addEventListener('submit', function(e) {
    e.preventDefault(); 
    
    const file = imageInput.files[0];
    if (!file) return;

    analyzeBtn.textContent = "Extracting Frequencies...";
    analyzeBtn.disabled = true;

    const formData = new FormData();
    formData.append('image', file);

    // Send the image to the Flask server
    // Send the image to the Flask server
    fetch('/predict', {
        method: 'POST',
        body: formData
    })
    .then(response => response.json())
    .then(data => {
        if (data.error) {
            alert("Error: " + data.error);
            resetForm();
        } else {
            // UPGRADE: Pass both prediction and confidence to the UI
            showResult(data.prediction, data.confidence);
        }
    })
    .catch(error => {
        console.error('Error:', error);
        alert("Failed to connect to the PyTorch backend. Is app.py running in your terminal?");
        resetForm();
    });
});

// 3. Display the final result
function showResult(predictionText, confidence) {
    resultCard.classList.remove('hidden');
    
    // UPGRADE: Format the text to include the percentage
    const displayText = `${predictionText} (${confidence}% Match)`;
    predictionOutput.textContent = displayText;
    
    if (predictionText.includes("Marked")) {
        predictionOutput.style.backgroundColor = "#fee2e2"; 
        predictionOutput.style.color = "#991b1b";
    } else if (predictionText.includes("Clean")) {
        predictionOutput.style.backgroundColor = "#dcfce3"; 
        predictionOutput.style.color = "#166534";
    } else {
        predictionOutput.style.backgroundColor = "#fef3c7"; 
        predictionOutput.style.color = "#92400e";
    }

    analyzeBtn.textContent = "Analyze Frequency";
    analyzeBtn.disabled = false;
}