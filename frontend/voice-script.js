const WS_URL = `ws://${window.location.host}/ws`;

let mediaRecorder;
let audioChunks = [];
const recordBtn = document.getElementById('record-btn');
const statusText = document.getElementById('status-text');
const aiTextElement = document.getElementById('ai-text');

let socket;
let aiResponse = "";

function connectWS() {
    socket = new WebSocket(WS_URL);
    socket.onmessage = (event) => {
        const data = JSON.parse(event.data);
        
        switch(data.type) {
            case 'status':
                statusText.innerText = data.message;
                break;
            case 'transcribed':
                statusText.innerText = `Siz: "${data.text}"`;
                aiResponse = ""; // Yangi javob uchun tozalash
                break;
            case 'token':
                aiResponse += data.content;
                aiTextElement.innerText = aiResponse;
                break;
            case 'done':
                statusText.innerText = "Javob yakunlandi.";
                break;
            case 'error':
                statusText.innerText = `Xato: ${data.message}`;
                break;
        }
        window.scrollTo(0, document.body.scrollHeight);
    };

    socket.onclose = () => {
        console.log("WS yopildi, qayta ulanish...");
        setTimeout(() => connectWS(), 2000);
    };
}

connectWS();

recordBtn.addEventListener('click', toggleRecording);

async function toggleRecording() {
    if (mediaRecorder && mediaRecorder.state === "recording") {
        mediaRecorder.stop();
        recordBtn.classList.remove('recording');
        statusText.innerText = "Ishlov berilmoqda...";
    } else {
        try {
            const audioConstraints = { audio: true };
            const stream = await navigator.mediaDevices.getUserMedia(audioConstraints);

            let mimeType = 'audio/webm'; 
            if (MediaRecorder.isTypeSupported('audio/webm;codecs=opus')) {
                mimeType = 'audio/webm;codecs=opus';
            } else if (MediaRecorder.isTypeSupported('audio/ogg;codecs=opus')) {
                mimeType = 'audio/ogg;codecs=opus';
            }
            console.log(`MediaRecorder uchun MIME turi: ${mimeType}`);

            mediaRecorder = new MediaRecorder(stream, { mimeType: mimeType });
            audioChunks = [];

            mediaRecorder.ondataavailable = (event) => {
                audioChunks.push(event.data);
            };

            mediaRecorder.onstop = async () => {
                let actualType = mediaRecorder.mimeType || mimeType;
                console.log(`MediaRecorder haqiqiy MIME turi: ${actualType}`);
                let cleanMimeType = actualType.split(';')[0];
                if (cleanMimeType === 'video/webm') cleanMimeType = 'audio/webm';
                console.log(`Yuborilayotgan MIME turi: ${cleanMimeType}`);

                const audioBlob = new Blob(audioChunks, { type: cleanMimeType });
                
                // Blobi base64 ga o'tkazib WS orqali yuborish
                const reader = new FileReader();
                reader.readAsDataURL(audioBlob);
                reader.onloadend = () => {
                    const base64data = reader.result.split(',')[1];
                    socket.send(JSON.stringify({
                        type: 'audio',
                        mime_type: cleanMimeType,
                        data: base64data,
                        user_id: 'voice_user'
                    }));
                };
            };

            mediaRecorder.start();
            recordBtn.classList.add('recording');
            statusText.innerText = "Eshitilmoqda...";
            aiTextElement.innerText = "";
        } catch (err) {
            console.error("Mikrofonga ruxsat berilmadi yoki MediaRecorder xatosi:", err);
            statusText.innerText = "Mikrofon topilmadi yoki xato yuz berdi!";
        }
    }
}