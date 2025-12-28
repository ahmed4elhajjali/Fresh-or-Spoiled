async function uploadImage() {
    const fileInput = document.getElementById('imageUpload');
    const modelSelect = document.getElementById('modelSelect');
    const file = fileInput.files[0];
    const modelType = modelSelect.value;

    if (!file) {
        alert("اختار صورة الأول!");
        return;
    }

    const formData = new FormData();
    formData.append("file", file);
    formData.append("model_type", modelType);

    const preview = document.getElementById('preview');
    preview.src = URL.createObjectURL(file);
    preview.style.display = "block";

    const resultDiv = document.getElementById('result');
    resultDiv.innerHTML = "جاري التحليل...";

    try {
        const response = await fetch("/predict", {
            method: "POST",
            body: formData
        });

        const data = await response.json();

        resultDiv.innerHTML = `
            <strong>النتيجة:</strong> ${data.class}<br>
            <strong>الثقة:</strong> ${data.confidence}<br>
            <strong>الموديل المستخدم:</strong> ${data.model_used}
        `;
    } catch (err) {
        resultDiv.innerHTML = "حصل خطأ!";
    }
}