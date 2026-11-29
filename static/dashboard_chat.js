(() => {
    let activeConversationId = null;
    let inFlightConversationId = null;
    let openConversationMenu = null;
    let openConversationMenuButton = null;
    let chatInitialized = false;

    const conversationList = document.getElementById('dashboardConversationList');
    const messages = document.getElementById('dashboardChatMessages');
    const input = document.getElementById('dashboardChatInput');
    const sendButton = document.getElementById('dashboardChatSend');
    const status = document.getElementById('dashboardChatStatus');
    const chatContainer = document.getElementById('dashboardChatContainer');
    const chatToggle = document.getElementById('toggleDashboardChat');
    const historyToggle = document.getElementById('toggleDashboardConversationList');
    const conversationSidebar = document.getElementById('dashboardConversationSidebar');
    const chatLayout = document.getElementById('dashboardChatLayout');

    async function requestJson(url, options = {}) {
        const response = await fetch(url, options);
        const data = await response.json();
        if (!response.ok) {
            throw new Error(data.error || 'The request failed.');
        }
        return data;
    }

    function closeConversationMenu() {
        if (!openConversationMenu) return;
        openConversationMenu.classList.add('hidden');
        openConversationMenu.remove();
        openConversationMenuButton.setAttribute('aria-expanded', 'false');
        openConversationMenu = null;
        openConversationMenuButton = null;
    }

    document.addEventListener('click', (event) => {
        const target = event.target;
        if (
            openConversationMenu &&
            target instanceof Node &&
            !openConversationMenu.contains(target) &&
            !openConversationMenuButton.contains(target)
        ) {
            closeConversationMenu();
        }
    });

    document.addEventListener('keydown', (event) => {
        if (event.key === 'Escape' && openConversationMenu) {
            const button = openConversationMenuButton;
            closeConversationMenu();
            button.focus();
        }
    });

    window.addEventListener('resize', closeConversationMenu);
    window.addEventListener('scroll', closeConversationMenu, true);

    function showWelcome() {
        messages.innerHTML = `
            <div class="py-8 text-center text-sm text-slate-500">
                <p class="mb-2">Ask questions across the earnings calls you have saved.</p>
                <p>For example: “Compare margin trends across my transcripts.”</p>
            </div>
        `;
    }

    function renderMessage(content, isUser) {
        const row = document.createElement('div');
        row.className = `flex ${isUser ? 'justify-end' : 'justify-start'}`;
        const bubble = document.createElement('div');
        bubble.className = `max-w-[85%] rounded-lg border px-4 py-3 text-sm shadow-sm ${
            isUser
                ? 'border-indigo-600 bg-indigo-600 text-white'
                : 'border-slate-200 bg-white text-slate-800'
        }`;

        if (isUser) {
            const paragraph = document.createElement('p');
            paragraph.className = 'whitespace-pre-wrap';
            paragraph.textContent = content;
            bubble.appendChild(paragraph);
        } else {
            const markdown = document.createElement('div');
            markdown.className = 'chat-markdown';
            const normalized = content.replace(/\\n/g, '\n');
            markdown.innerHTML = DOMPurify.sanitize(marked.parse(normalized, {
                gfm: true,
                breaks: true
            }));
            bubble.appendChild(markdown);
        }

        row.appendChild(bubble);
        messages.appendChild(row);
        messages.scrollTop = messages.scrollHeight;
    }

    function setMenuVisible(menu, button, visible) {
        if (!visible) {
            if (openConversationMenu === menu) closeConversationMenu();
            return;
        }

        closeConversationMenu();
        const buttonRect = button.getBoundingClientRect();
        const viewportWidth = document.documentElement.clientWidth || window.innerWidth;
        menu.style.position = 'fixed';
        menu.style.width = '10rem';
        menu.style.maxWidth = 'calc(100vw - 16px)';
        menu.style.left = 'auto';
        menu.style.right = `${Math.max(8, viewportWidth - buttonRect.right)}px`;
        menu.style.top = '0px';
        menu.style.visibility = 'hidden';
        document.body.appendChild(menu);
        menu.classList.remove('hidden');
        const menuRect = menu.getBoundingClientRect();
        const top = buttonRect.bottom + menuRect.height + 8 <= window.innerHeight
            ? buttonRect.bottom + 4
            : Math.max(8, buttonRect.top - menuRect.height - 4);
        menu.style.top = `${top}px`;
        menu.style.visibility = '';
        openConversationMenu = menu;
        openConversationMenuButton = button;
        button.setAttribute('aria-expanded', 'true');
    }

    function buildConversationItem(conversation, selectedId) {
        const item = document.createElement('div');
        item.className = `rounded-lg px-2 py-2 ${
            conversation.conversation_id === selectedId
                ? 'bg-indigo-50 text-indigo-800'
                : 'text-slate-700 hover:bg-slate-50'
        }`;

        const row = document.createElement('div');
        row.className = 'flex items-start gap-1';
        const selectButton = document.createElement('button');
        selectButton.type = 'button';
        selectButton.className = 'min-w-0 flex-1 text-left focus:outline-none focus:ring-2 focus:ring-indigo-500';

        const title = document.createElement('span');
        title.className = 'block truncate text-sm font-medium';
        title.textContent = conversation.title;
        selectButton.appendChild(title);

        const updated = document.createElement('span');
        updated.className = 'mt-0.5 block text-xs text-slate-500';
        updated.textContent = new Date(conversation.updated_at).toLocaleString();
        selectButton.appendChild(updated);
        selectButton.addEventListener('click', () => selectConversation(conversation.conversation_id));
        row.appendChild(selectButton);

        const actionsButton = document.createElement('button');
        actionsButton.type = 'button';
        actionsButton.className = 'shrink-0 rounded p-1 text-slate-500 hover:bg-white hover:text-slate-800 focus:outline-none focus:ring-2 focus:ring-indigo-500';
        actionsButton.setAttribute('aria-label', `Actions for ${conversation.title}`);
        actionsButton.setAttribute('aria-expanded', 'false');
        actionsButton.innerHTML = `
            <svg xmlns="http://www.w3.org/2000/svg" class="h-5 w-5" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
                <circle cx="5" cy="12" r="1.75"></circle>
                <circle cx="12" cy="12" r="1.75"></circle>
                <circle cx="19" cy="12" r="1.75"></circle>
            </svg>
        `;
        row.appendChild(actionsButton);
        item.appendChild(row);

        const menu = document.createElement('div');
        menu.className = 'hidden fixed z-50 w-40 overflow-hidden rounded-lg border border-slate-200 bg-white p-1 shadow-lg';
        menu.setAttribute('role', 'group');
        menu.setAttribute('aria-label', `Actions for ${conversation.title}`);

        const addAction = (label, action, destructive = false) => {
            const button = document.createElement('button');
            button.type = 'button';
            button.className = destructive
                ? 'block w-full whitespace-nowrap rounded-md px-3 py-2 text-left text-xs font-medium text-red-700 hover:bg-red-50 focus:outline-none focus:ring-2 focus:ring-red-500'
                : 'block w-full whitespace-nowrap rounded-md px-3 py-2 text-left text-xs font-medium text-slate-700 hover:bg-slate-50 focus:outline-none focus:ring-2 focus:ring-indigo-500';
            button.textContent = label;
            button.addEventListener('click', async () => {
                setMenuVisible(menu, actionsButton, false);
                try {
                    await action(conversation);
                } catch (error) {
                    console.error(`Failed to ${label.toLowerCase()} conversation:`, error);
                    alert(`Failed to ${label.toLowerCase()} conversation: ${error.message}`);
                }
            });
            menu.appendChild(button);
        };
        addAction('Rename', renameConversation);
        addAction('Download', (current) => downloadConversation(current.conversation_id));
        addAction('Delete', deleteConversation, true);

        actionsButton.addEventListener('click', (event) => {
            setMenuVisible(menu, actionsButton, openConversationMenu !== menu);
            if (event.detail === 0 && openConversationMenu === menu) {
                menu.querySelector('button')?.focus();
            }
        });
        return item;
    }

    async function refreshConversationList(selectedId = activeConversationId) {
        closeConversationMenu();
        const data = await requestJson('/api/v1/dashboard/chat/conversations');
        conversationList.replaceChildren();

        if (data.conversations.length === 0) {
            const emptyMessage = document.createElement('p');
            emptyMessage.className = 'px-2 py-3 text-xs text-slate-500';
            emptyMessage.textContent = 'No conversations yet.';
            conversationList.appendChild(emptyMessage);
            return data.conversations;
        }

        data.conversations.forEach((conversation) => {
            conversationList.appendChild(buildConversationItem(conversation, selectedId));
        });
        return data.conversations;
    }

    async function selectConversation(conversationId) {
        try {
            const data = await requestJson(
                `/api/v1/dashboard/chat/conversations/${conversationId}`
            );
            activeConversationId = conversationId;
            messages.replaceChildren();
            if (data.messages.length === 0) {
                showWelcome();
            } else {
                data.messages.forEach((message) => {
                    renderMessage(message.content, message.role === 'user');
                });
            }
            await refreshConversationList(conversationId);
            status.textContent = '';
        } catch (error) {
            console.error('Error loading dashboard conversation:', error);
            status.textContent = `Could not load conversation: ${error.message}`;
        }
    }

    async function createConversation() {
        const data = await requestJson('/api/v1/dashboard/chat/conversations', {
            method: 'POST'
        });
        activeConversationId = data.conversation.conversation_id;
        await selectConversation(activeConversationId);
        input.focus();
    }

    async function renameConversation(conversation) {
        const title = window.prompt('Rename conversation', conversation.title);
        if (title === null) return;
        await requestJson(
            `/api/v1/dashboard/chat/conversations/${conversation.conversation_id}`,
            {
                method: 'PATCH',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ title })
            }
        );
        await refreshConversationList(activeConversationId);
    }

    async function deleteConversation(conversation) {
        if (inFlightConversationId === conversation.conversation_id) {
            alert('Wait for the current response to finish before deleting this conversation.');
            return;
        }
        if (!window.confirm(`Delete "${conversation.title}" and its messages? This cannot be undone.`)) {
            return;
        }
        await requestJson(
            `/api/v1/dashboard/chat/conversations/${conversation.conversation_id}`,
            { method: 'DELETE' }
        );
        const wasActive = activeConversationId === conversation.conversation_id;
        if (wasActive) {
            activeConversationId = null;
            showWelcome();
        }
        const conversations = await refreshConversationList(activeConversationId);
        if (wasActive && conversations.length > 0) {
            await selectConversation(conversations[0].conversation_id);
        }
    }

    async function downloadConversation(conversationId) {
        const response = await fetch(
            `/api/v1/dashboard/chat/conversations/${conversationId}/export`
        );
        if (!response.ok) {
            const data = await response.json().catch(() => ({}));
            throw new Error(data.error || 'Failed to download conversation');
        }
        const disposition = response.headers.get('Content-Disposition');
        const filename = disposition?.match(/filename="?([^";]+)"?/)?.[1]
            || `dashboard_conversation_${conversationId}.json`;
        const url = window.URL.createObjectURL(await response.blob());
        const link = document.createElement('a');
        link.href = url;
        link.download = filename;
        link.hidden = true;
        document.body.appendChild(link);
        link.click();
        link.remove();
        window.URL.revokeObjectURL(url);
    }

    document.getElementById('dashboardNewConversation').addEventListener('click', async (event) => {
        const button = event.currentTarget;
        button.disabled = true;
        try {
            await createConversation();
        } catch (error) {
            console.error('Error creating dashboard conversation:', error);
            status.textContent = `Could not create conversation: ${error.message}`;
        } finally {
            button.disabled = false;
        }
    });

    document.getElementById('dashboardChatForm').addEventListener('submit', async (event) => {
        event.preventDefault();
        const message = input.value.trim();
        if (!message) return;

        try {
            if (activeConversationId === null) await createConversation();
        } catch (error) {
            console.error('Error creating dashboard conversation:', error);
            status.textContent = `Could not create conversation: ${error.message}`;
            return;
        }

        const conversationId = activeConversationId;
        inFlightConversationId = conversationId;
        input.value = '';
        input.disabled = true;
        sendButton.disabled = true;
        status.textContent = 'Thinking...';
        renderMessage(message, true);

        const typingIndicator = document.createElement('p');
        typingIndicator.className = 'text-sm text-slate-500';
        typingIndicator.textContent = 'Thinking...';
        typingIndicator.id = 'dashboardChatTyping';
        messages.appendChild(typingIndicator);
        messages.scrollTop = messages.scrollHeight;

        try {
            const data = await requestJson('/api/v1/dashboard/chat', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    conversation_id: conversationId,
                    message
                })
            });
            typingIndicator.remove();
            if (activeConversationId === conversationId) {
                renderMessage(data.response, false);
                status.textContent = '';
            }
            await refreshConversationList(activeConversationId);
        } catch (error) {
            typingIndicator.remove();
            if (activeConversationId === conversationId) {
                renderMessage(`Sorry, I couldn't answer: ${error.message}`, false);
            }
            console.error('Dashboard chat error:', error);
            status.textContent = `Chat request failed: ${error.message}`;
            try {
                await refreshConversationList(activeConversationId);
            } catch (refreshError) {
                console.error('Failed to refresh dashboard conversations:', refreshError);
            }
        } finally {
            inFlightConversationId = null;
            input.disabled = false;
            sendButton.disabled = false;
            input.focus();
        }
    });

    async function initialize() {
        if (chatInitialized) return;
        chatInitialized = true;
        try {
            const conversations = await refreshConversationList(null);
            if (conversations.length > 0) {
                await selectConversation(conversations[0].conversation_id);
            } else {
                showWelcome();
            }
        } catch (error) {
            chatInitialized = false;
            console.error('Error initializing dashboard chat:', error);
            status.textContent = `Could not load conversations: ${error.message}`;
        }
    }

    chatToggle.addEventListener('click', () => {
        const isVisible = !chatContainer.classList.contains('hidden');
        closeConversationMenu();
        chatContainer.classList.toggle('hidden');
        chatToggle.setAttribute('aria-expanded', String(!isVisible));
        historyToggle.classList.toggle('hidden', isVisible);
        historyToggle.classList.toggle('inline-flex', !isVisible);
        historyToggle.classList.toggle('items-center', !isVisible);
        if (!isVisible) initialize();
    });

    historyToggle.addEventListener('click', () => {
        const isVisible = !conversationSidebar.classList.contains('hidden');
        closeConversationMenu();
        conversationSidebar.classList.toggle('hidden', isVisible);
        if (isVisible) {
            chatLayout.style.gridTemplateColumns = 'minmax(0, 1fr)';
        } else {
            chatLayout.style.removeProperty('grid-template-columns');
        }
        historyToggle.setAttribute('aria-expanded', String(!isVisible));
    });
})();
