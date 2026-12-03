
// =========================================
// 1. USER SESSION
// =========================================

let userId = sessionStorage.getItem("foodAIUserId");

if (!userId) {
    userId = crypto.randomUUID();
    sessionStorage.setItem("foodAIUserId", userId);
}


// =========================================
// 2. DOM ELEMENTS
// =========================================

const imageForm = document.getElementById("imageForm");
const foodImage = document.getElementById("foodImage");
const imagePreview = document.getElementById("imagePreview");
const modelType = document.getElementById("modelType");
const userChoice = document.getElementById("userChoice");
const analyzeBtn = document.getElementById("analyzeBtn");
const uploadStatus = document.getElementById("uploadStatus");
const resultContent = document.getElementById("resultContent");
const resultsSection = document.getElementById("results");

const chatForm = document.getElementById("chatForm");
const chatMessage = document.getElementById("chatMessage");
const chatBox = document.getElementById("chatBox");
const chatSendBtn = document.getElementById("chatSendBtn");
const chatStatus = document.getElementById("chatStatus");


// =========================================
// 3. MARKDOWN RENDERING
// =========================================

function renderMarkdown(element, content) {
    if (!element) return;

    const markdown = String(content ?? "");

    // Convert Markdown into HTML.
    const html = marked.parse(markdown);

    // Sanitize HTML before inserting it into the page.
    element.innerHTML = DOMPurify.sanitize(html);
}


// =========================================
// 4. API RESPONSE HELPER
// =========================================

function getResponseText(
    result,
    fallback = "No response received."
) {
    if (typeof result?.data === "string") {
        return result.data;
    }

    if (
        typeof result?.message === "string" &&
        result.message.trim()
    ) {
        return result.message;
    }

    if (typeof result?.data?.response === "string") {
        return result.data.response;
    }

    return fallback;
}


// =========================================
// 5. IMAGE PREVIEW
// =========================================

if (foodImage && imagePreview) {

    foodImage.addEventListener("change", () => {

        const file = foodImage.files?.[0];

        if (!file) {
            imagePreview.src = "";
            imagePreview.style.display = "none";
            return;
        }

        const allowedTypes = [
            "image/jpeg",
            "image/png",
            "image/webp"
        ];

        if (!allowedTypes.includes(file.type)) {

            foodImage.value = "";
            imagePreview.src = "";
            imagePreview.style.display = "none";

            if (uploadStatus) {
                uploadStatus.textContent =
                    "Please select a JPG, PNG, or WebP image.";

                uploadStatus.classList.add("error");
            }

            return;
        }

        imagePreview.src = URL.createObjectURL(file);
        imagePreview.style.display = "block";

        if (uploadStatus) {
            uploadStatus.textContent = "";
            uploadStatus.classList.remove("error");
        }
    });
}


// =========================================
// 6. IMAGE ANALYSIS
// =========================================

if (imageForm) {

    imageForm.addEventListener("submit", async (event) => {

        event.preventDefault();

        const file = foodImage?.files?.[0];

        if (!file) {

            if (uploadStatus) {
                uploadStatus.textContent =
                    "Please upload a food image first.";

                uploadStatus.classList.add("error");
            }

            return;
        }

        const formData = new FormData();

        formData.append("image", file);

        formData.append(
            "model_type",
            modelType?.value || "resnet50"
        );

        formData.append(
            "user_choice",
            userChoice?.value || "both"
        );

        formData.append("user_id", userId);


        if (analyzeBtn) {
            analyzeBtn.disabled = true;
            analyzeBtn.textContent = "Analyzing...";
        }

        if (uploadStatus) {
            uploadStatus.textContent =
                "Analyzing your food image. Please wait...";

            uploadStatus.classList.remove("error");
        }

        if (resultsSection) {
            resultsSection.style.display = "none";
        }


        try {

            const response = await fetch("/api/v1/image", {
                method: "POST",
                body: formData
            });

            const result = await response.json();

            if (!response.ok || result.success === false) {

                throw new Error(
                    result.detail ||
                    result.message ||
                    "Image analysis failed. Please try again."
                );
            }

            const responseText = getResponseText(
                result,
                "Image analysis completed, but no result was returned."
            );

            // Render AI response as Markdown.
            renderMarkdown(resultContent, responseText);

            if (resultsSection) {

                resultsSection.style.display = "block";

                resultsSection.scrollIntoView({
                    behavior: "smooth",
                    block: "start"
                });
            }

            if (uploadStatus) {
                uploadStatus.textContent =
                    "Analysis completed successfully.";

                uploadStatus.classList.remove("error");
            }

        } catch (error) {

            console.error("Image analysis error:", error);

            if (uploadStatus) {
                uploadStatus.textContent =
                    error.message || "Something went wrong.";

                uploadStatus.classList.add("error");
            }

        } finally {

            if (analyzeBtn) {
                analyzeBtn.disabled = false;
                analyzeBtn.textContent = "Analyze Food";
            }
        }
    });
}


// =========================================
// 7. CHAT MESSAGE DISPLAY
// =========================================

function addChatMessage(content, sender) {

    if (!chatBox) return;

    const messageElement = document.createElement("div");

    messageElement.classList.add("chat-message");

    if (sender === "user") {

        messageElement.classList.add("user-message");

        // User messages remain plain text.
        messageElement.textContent = content;

    } else {

        messageElement.classList.add("ai-message");

        // AI messages support Markdown.
        renderMarkdown(messageElement, content);
    }

    chatBox.appendChild(messageElement);

    chatBox.scrollTop = chatBox.scrollHeight;
}


// =========================================
// 8. CHAT REQUEST
// =========================================

if (chatForm) {

    chatForm.addEventListener("submit", async (event) => {

        event.preventDefault();

        const message = chatMessage?.value.trim();

        if (!message) {

            if (chatStatus) {
                chatStatus.textContent =
                    "Please enter a message.";

                chatStatus.classList.add("error");
            }

            return;
        }

        // Display user's message.
        addChatMessage(message, "user");

        chatMessage.value = "";

        if (chatSendBtn) {
            chatSendBtn.disabled = true;
            chatSendBtn.textContent = "Sending...";
        }

        if (chatStatus) {
            chatStatus.textContent = "";
            chatStatus.classList.remove("error");
        }


        try {

            const response = await fetch("/api/v1/chat", {

                method: "POST",

                headers: {
                    "Content-Type": "application/json"
                },

                body: JSON.stringify({
                    user_id: userId,
                    user_message: message
                })
            });

            const result = await response.json();

            if (!response.ok || result.success === false) {

                throw new Error(
                    result.detail ||
                    result.message ||
                    "Unable to send your message. Please try again."
                );
            }

            const responseText = getResponseText(result);

            // Display AI response with Markdown formatting.
            addChatMessage(responseText, "ai");

        } catch (error) {

            console.error("Chat error:", error);

            if (chatStatus) {
                chatStatus.textContent =
                    error.message || "Something went wrong.";

                chatStatus.classList.add("error");
            }

        } finally {

            if (chatSendBtn) {
                chatSendBtn.disabled = false;
                chatSendBtn.textContent = "Send";
            }

            chatMessage?.focus();
        }
    });
}
