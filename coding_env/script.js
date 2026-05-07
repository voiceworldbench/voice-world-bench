// Initialize Lucide icons
lucide.createIcons();

// Elements
const toggleMicBtn = document.getElementById('toggle-mic');
const voiceButton = document.getElementById('voice-button');
const visualizer = document.getElementById('visualizer');
const chatHistory = document.getElementById('chat-history');
const agentInput = document.getElementById('agent-input');
const sendButton = document.getElementById('send-button');
const fileItems = document.querySelectorAll('.file-item');
const tabs = document.querySelectorAll('.tab');

let isRecording = false;

// Voice Interaction Logic
function toggleRecording() {
  isRecording = !isRecording;

  if (isRecording) {
    voiceButton.classList.add('recording');
    toggleMicBtn.classList.add('active');
    visualizer.classList.remove('inactive');
    voiceButton.querySelector('.voice-status').textContent = 'Listening...';

    // Add a temporary user message
    const messageDiv = document.createElement('div');
    messageDiv.className = 'message user-message temp-recording';
    messageDiv.innerHTML = `
            <div class="message-avatar"><i data-lucide="user"></i></div>
            <div class="message-content">
                <em>Recording audio...</em>
            </div>
        `;
    chatHistory.appendChild(messageDiv);
    lucide.createIcons({ root: messageDiv });
    scrollToBottom();
  } else {
    voiceButton.classList.remove('recording');
    toggleMicBtn.classList.remove('active');
    visualizer.classList.add('inactive');
    voiceButton.querySelector('.voice-status').textContent = 'Tap to speak';

    // Remove temporary recording message and replace with recognized text
    const tempMsg = document.querySelector('.temp-recording');
    if (tempMsg) tempMsg.remove();

    addUserMessage("Please write a hello world function.");

    // Simulate agent processing and responding
    setTimeout(() => {
      addAgentMessage("Sure! Let me check the file and add a `helloWorld` function for you.");

      // Simulate agent updating code
      setTimeout(() => {
        const pre = document.querySelector('.code-content pre code');
        let curCode = pre.textContent;

        // Add helloWorld function
        let newCode = `<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>Voice Agent Env</title>
</head>
<body>
    <script>
        function helloWorld() {
            console.log("Hello, from your voice agent!");
        }
        
        helloWorld();
    </script>
</body>
</html>`;

        // Use a simple naive replace for demonstration to update the content
        pre.textContent = newCode;
        if (window.files) window.files['index.html'] = newCode;
        if (window.updateEditorContent) window.updateEditorContent();

      }, 1000);

    }, 1000);
  }
}

function addUserMessage(text) {
  const div = document.createElement('div');
  div.className = 'message user-message';
  div.innerHTML = `
        <div class="message-avatar"><i data-lucide="user"></i></div>
        <div class="message-content">${text}</div>
    `;
  chatHistory.appendChild(div);
  lucide.createIcons({ root: div });
  scrollToBottom();
}

function addAgentMessage(text) {
  const div = document.createElement('div');
  div.className = 'message agent-message';
  div.innerHTML = `
        <div class="message-avatar"><i data-lucide="bot"></i></div>
        <div class="message-content">${text}</div>
    `;
  chatHistory.appendChild(div);
  lucide.createIcons({ root: div });
  scrollToBottom();
}

function scrollToBottom() {
  chatHistory.scrollTop = chatHistory.scrollHeight;
}

// Event Listeners
voiceButton.addEventListener('click', toggleRecording);
toggleMicBtn.addEventListener('click', toggleRecording);

sendButton.addEventListener('click', () => {
  const text = agentInput.value.trim();
  if (text) {
    addUserMessage(text);
    agentInput.value = '';
    setTimeout(() => {
      addAgentMessage(`I see you typed: "${text}". I am a simulated agent right now, but I can assist you with your code.`);
    }, 1000);
  }
});

agentInput.addEventListener('keypress', (e) => {
  if (e.key === 'Enter') {
    sendButton.click();
  }
});

// State Management
window.files = {
  'index.html': `<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>Voice Agent Env</title>
</head>
<body>
    <!-- Code environment -->
</body>
</html>`,
  'index.css': `:root {
    --bg-main: #0a0a0a;
}
body {
    background-color: var(--bg-main);
}`,
  'script.js': `console.log("Hello, World!");`
};

window.currentFile = 'index.html';

window.getFileIconClass = function (filename) {
  if (filename.endsWith('.html')) return 'html-icon';
  if (filename.endsWith('.css')) return 'css-icon';
  if (filename.endsWith('.js')) return 'js-icon';
  if (filename.endsWith('.py')) return 'py-icon';
  return '';
}

window.updateEditorContent = function () {
  const codeContent = document.querySelector('.code-content pre code');
  codeContent.textContent = window.files[window.currentFile];

  // syntax highlighting manually if desired later

  // Update breadcrumbs
  const breadcrumbFilename = document.querySelector('.editor-breadcrumbs span:last-child');
  if (breadcrumbFilename) {
    breadcrumbFilename.textContent = window.currentFile;
  }

  // Update line numbers
  const linesCount = window.files[window.currentFile].split('\\n').length;
  const lineNumbers = document.querySelector('.line-numbers');
  lineNumbers.innerHTML = Array.from({ length: Math.max(linesCount, 10) }, (_, i) => `<span>${i + 1}</span>`).join('');
}

window.handleFileClick = function (filename) {
  window.currentFile = filename;

  // Update sidebar active class
  fileItems.forEach(item => {
    const itemFilename = item.querySelector('span').textContent;
    if (itemFilename === filename) {
      item.classList.add('active');
    } else {
      item.classList.remove('active');
    }
  });

  // Update Tabs
  const tabsContainer = document.querySelector('.editor-tabs');
  let tabExists = false;
  document.querySelectorAll('.tab').forEach(tab => {
    const tabSpan = tab.querySelector('span:not(.close-tab)');
    if (tabSpan && tabSpan.textContent === filename) {
      tabExists = true;
      tab.style.display = 'flex'; // reveal if hidden
      tab.classList.add('active');
    } else {
      tab.classList.remove('active');
    }
  });

  if (!tabExists) {
    // Create new tab
    const tab = document.createElement('div');
    tab.className = 'tab active';
    tab.innerHTML = `
            <i data-lucide="file-code-2" class="file-icon ${window.getFileIconClass(filename)}"></i>
            <span>${filename}</span>
            <i data-lucide="x" class="close-tab"></i>
        `;
    tabsContainer.appendChild(tab);
    lucide.createIcons({ root: tab });

    tab.addEventListener('click', () => window.handleFileClick(filename));

    tab.querySelector('.close-tab').addEventListener('click', (e) => {
      e.stopPropagation();
      tab.style.display = 'none';
      // logic to focus another tab can go here
    });
  }

  window.updateEditorContent();
}

// Setup rename handling hook functionality
let isRenaming = false;
window.enableRename = function (item, oldFilename) {
  if (isRenaming) return;
  isRenaming = true;

  const span = item.querySelector('span');
  const input = document.createElement('input');
  input.type = 'text';
  input.value = oldFilename;
  input.className = 'rename-input';
  input.style.width = '100%';
  input.style.background = 'var(--bg-tertiary)';
  input.style.color = 'var(--text-main)';
  input.style.border = '1px solid var(--accent)';
  input.style.outline = 'none';
  input.style.padding = '2px 4px';
  input.style.fontSize = '13px';

  span.replaceWith(input);
  input.focus();
  // Select just the name without extension if possible
  const dotIndex = oldFilename.lastIndexOf('.');
  if (dotIndex > 0) input.setSelectionRange(0, dotIndex);
  else input.select();

  const finishRename = () => {
    if (!isRenaming) return;
    isRenaming = false;

    let newFilename = input.value.trim() || oldFilename;
    // Don't rename if name already exists and it's not the same file
    if (newFilename !== oldFilename) {
      if (window.files[newFilename] !== undefined) {
        alert("File already exists");
        newFilename = oldFilename;
      } else {
        // Move file data
        window.files[newFilename] = window.files[oldFilename];
        delete window.files[oldFilename];

        // Update current file if this was active
        if (window.currentFile === oldFilename) {
          window.currentFile = newFilename;
        }

        // Update any open tabs with old filename
        document.querySelectorAll('.tab').forEach(tab => {
          const tabSpan = tab.querySelector('span:not(.close-tab)');
          if (tabSpan && tabSpan.textContent === oldFilename) {
            tabSpan.textContent = newFilename;
            // update icon in tab just in case extension changed
            const icon = tab.querySelector('.file-icon');
            icon.className = `file-icon ${window.getFileIconClass(newFilename)}`;
            lucide.createIcons({ root: tab });
          }
        });
      }
    }

    // Restore DOM
    const newSpan = document.createElement('span');
    newSpan.textContent = newFilename;
    input.replaceWith(newSpan);

    // Update icon if extension changed
    const itemIcon = item.querySelector('.file-icon');
    itemIcon.className = `file-icon ${window.getFileIconClass(newFilename)}`;
    lucide.createIcons({ root: item });

    window.updateEditorContent();
  };

  input.addEventListener('blur', finishRename);
  input.addEventListener('keydown', (e) => {
    if (e.key === 'Enter') finishRename();
    if (e.key === 'Escape') {
      input.value = oldFilename; // Reset on cancel
      finishRename();
    }
  });
};

// Sidebar Interactions
fileItems.forEach(item => {
  // skip folder
  if (item.querySelector('.folder-icon')) return;

  const filename = item.querySelector('span').textContent;
  item.addEventListener('click', (e) => {
    if (e.target.tagName !== 'INPUT') {
      window.handleFileClick(item.querySelector('span').textContent);
    }
  });

  item.addEventListener('dblclick', (e) => {
    const currentName = item.querySelector('span').textContent;
    window.enableRename(item, currentName);
  });
});

// Tab Interactions
tabs.forEach(tab => {
  const filenameSpan = tab.querySelector('span:not(.close-tab)');
  if (filenameSpan) {
    const filename = filenameSpan.textContent;
    tab.addEventListener('click', () => window.handleFileClick(filename));
  }
});

// Close tab logic
document.querySelectorAll('.close-tab').forEach(btn => {
  btn.addEventListener('click', (e) => {
    e.stopPropagation(); // prevent tab click
    e.target.closest('.tab').style.display = 'none';
  });
});

// Setup Code Editor to be Editable
const codeContainer = document.querySelector('.code-content pre code');
// Note: Normally contenteditable on code causes issues with syntax highlighting spans, 
// using pure textContent for editing.
codeContainer.setAttribute('contenteditable', 'true');
codeContainer.style.outline = 'none';

codeContainer.addEventListener('input', (e) => {
  window.files[window.currentFile] = codeContainer.textContent;

  // Update line numbers dynamically
  const linesCount = window.files[window.currentFile].split('\\n').length;
  const lineNumbers = document.querySelector('.line-numbers');
  lineNumbers.innerHTML = Array.from({ length: Math.max(linesCount, 10) }, (_, i) => `<span>${i + 1}</span>`).join('');
});

// Initial File Load
window.updateEditorContent();

// Logic for intercepting console.log and rendering output
const outputPanel = document.getElementById('output-panel');
const outputContent = document.getElementById('output-content');
const closeOutput = document.getElementById('close-output');

closeOutput.addEventListener('click', () => {
  outputPanel.style.display = 'none';
});

function appendOutput(text, type = 'info') {
  outputPanel.style.display = 'block';
  const div = document.createElement('div');
  div.className = `log-entry log-${type}`;
  div.textContent = text;
  outputContent.appendChild(div);
  outputContent.scrollTop = outputContent.scrollHeight;
}

// Override console logging temporarily for eval execution
const originalConsoleLog = console.log;
const originalConsoleError = console.error;

function runCurrentFile() {
  const code = window.files[window.currentFile];

  // Only run javascript and python
  if (!window.currentFile.endsWith('.js') && !window.currentFile.endsWith('.py')) {
    appendOutput(`Cannot execute ${window.currentFile}. VoiceAgent Env currently only supports executing JavaScript (.js) and Python (.py) files.`, 'error');
    return;
  }

  appendOutput(`\n> Running ${window.currentFile}...`);

  // Intercept logs
  console.log = (...args) => {
    appendOutput(args.map(a => typeof a === 'object' ? JSON.stringify(a) : String(a)).join(' '), 'info');
    originalConsoleLog(...args);
  };

  console.error = (...args) => {
    appendOutput(args.map(a => typeof a === 'object' ? JSON.stringify(a) : String(a)).join(' '), 'error');
    originalConsoleError(...args);
  };

  try {
    // Evaluate the code
    if (window.currentFile.endsWith('.js')) {
      const result = eval(code);
      if (result !== undefined) {
        appendOutput(`< ${String(result)}`, 'info');
      }
    } else if (window.currentFile.endsWith('.py')) {
      appendOutput("Simulating Python Server Execution...", 'info');
      setTimeout(() => {
        // Just simulate a python script run dynamically over a network API
        if (code.includes('print')) {
          const match = code.match(/print\(['"]([^'"]+)['"]\)/);
          if (match) appendOutput(`[Python Output] ${match[1]}`, 'info');
          else appendOutput(`[Python Output] Execution complete.`, 'info');
        } else {
          appendOutput(`[Python Check] Valid syntax`, 'info');
        }
      }, 600);
    }
  } catch (error) {
    appendOutput(error.toString(), 'error');
  } finally {
    // Restore logs
    console.log = originalConsoleLog;
    console.error = originalConsoleError;
  }
}

// Dropdown Menu Logic
document.querySelectorAll('.dropdown div:not(.divider)').forEach(menuBtn => {
  menuBtn.addEventListener('click', (e) => {
    const action = e.target.textContent;
    console.log(`Dropdown Menu Action Triggered: ${action}`);

    // Hide the popup immediately
    const dropdown = e.target.closest('.dropdown');
    if (dropdown) {
      dropdown.style.display = 'none';
      setTimeout(() => dropdown.style.display = '', 100);
    }

    // Handle Action
    if (action === "New File") {
      const newFilename = `untitled-${Object.keys(window.files).length}.js`;
      window.files[newFilename] = "// Start writing Javascript...";

      const fileTree = document.querySelector('.file-tree');
      const newFileDiv = document.createElement('div');
      newFileDiv.className = 'file-item';
      newFileDiv.innerHTML = `
                <i data-lucide="file-code-2" class="file-icon js-icon"></i>
                <span>${newFilename}</span>
            `;
      fileTree.appendChild(newFileDiv);
      lucide.createIcons({ root: newFileDiv });

      newFileDiv.addEventListener('click', (e) => {
        if (e.target.tagName !== 'INPUT') {
          window.handleFileClick(newFileDiv.querySelector('span').textContent);
        }
      });
      newFileDiv.addEventListener('dblclick', () => {
        window.enableRename(newFileDiv, newFileDiv.querySelector('span').textContent);
      });

      window.handleFileClick(newFilename);

    } else if (action === "Exit") {
      alert("Exit environment action triggered.");
    } else if (action === "Save") {
      addAgentMessage(`You manually saved \`${window.currentFile}\`.`);
    } else if (action === "Run File") {
      runCurrentFile();
    } else if (action === "Clear Output") {
      outputContent.innerHTML = '';
      outputPanel.style.display = 'none';
    }
  });
});
