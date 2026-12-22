document.addEventListener("DOMContentLoaded", function () {
  // Mobile sidebar toggle
  const sidebar = document.getElementById("sidebar");
  const backdrop = document.getElementById("sidebarBackdrop");
  const toggleBtn = document.getElementById("sidebarToggle");

  function closeSidebar() {
    if (sidebar) sidebar.classList.remove("show");
    if (backdrop) backdrop.classList.remove("show");
  }

  if (toggleBtn && sidebar && backdrop) {
    toggleBtn.addEventListener("click", function () {
      sidebar.classList.toggle("show");
      backdrop.classList.toggle("show");
    });
    backdrop.addEventListener("click", closeSidebar);
  }

  // Upload dropzone interaction
  const dropzone = document.getElementById("uploadDropzone");
  const fileInput = document.getElementById("datasetFileInput");
  const fileSummary = document.getElementById("selectedFileSummary");
  const fileNameEl = document.getElementById("selectedFileName");
  const fileSizeEl = document.getElementById("selectedFileSize");

  function formatBytes(bytes) {
    if (bytes < 1024) return bytes + " B";
    if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + " KB";
    return (bytes / (1024 * 1024)).toFixed(2) + " MB";
  }

  function showSelectedFile(file) {
    if (!file || !fileSummary || !fileNameEl || !fileSizeEl) return;
    fileNameEl.textContent = file.name;
    fileSizeEl.textContent = formatBytes(file.size);
    fileSummary.classList.remove("d-none");
  }

  if (dropzone && fileInput) {
    dropzone.addEventListener("click", function () {
      fileInput.click();
    });

    fileInput.addEventListener("change", function () {
      if (fileInput.files && fileInput.files.length > 0) {
        showSelectedFile(fileInput.files[0]);
      }
    });

    ["dragenter", "dragover"].forEach(function (evt) {
      dropzone.addEventListener(evt, function (e) {
        e.preventDefault();
        dropzone.classList.add("drag-over");
      });
    });

    ["dragleave", "drop"].forEach(function (evt) {
      dropzone.addEventListener(evt, function (e) {
        e.preventDefault();
        dropzone.classList.remove("drag-over");
      });
    });

    dropzone.addEventListener("drop", function (e) {
      const files = e.dataTransfer ? e.dataTransfer.files : null;
      if (files && files.length > 0) {
        fileInput.files = files;
        showSelectedFile(files[0]);
      }
    });
  }

  // Delete confirmation modal wiring
  const deleteModal = document.getElementById("deleteDatasetModal");
  if (deleteModal) {
    deleteModal.addEventListener("show.bs.modal", function (event) {
      const trigger = event.relatedTarget;
      if (!trigger) return;
      const actionUrl = trigger.getAttribute("data-delete-url");
      const datasetName = trigger.getAttribute("data-dataset-name");
      const form = deleteModal.querySelector("#deleteDatasetForm");
      const nameTarget = deleteModal.querySelector("#deleteDatasetName");
      if (form && actionUrl) form.setAttribute("action", actionUrl);
      if (nameTarget && datasetName) nameTarget.textContent = datasetName;
    });
  }

  // Auto-dismiss info/success alerts after 5s
  document.querySelectorAll(".alert.auto-dismiss").forEach(function (alertEl) {
    setTimeout(function () {
      const instance = bootstrap.Alert.getOrCreateInstance(alertEl);
      instance.close();
    }, 5000);
  });

  // Password visibility toggles
  document.querySelectorAll("[data-toggle-password]").forEach(function (btn) {
    btn.addEventListener("click", function () {
      const targetId = btn.getAttribute("data-toggle-password");
      const input = document.getElementById(targetId);
      const icon = btn.querySelector("i");
      if (!input) return;
      const isPassword = input.type === "password";
      input.type = isPassword ? "text" : "password";
      if (icon) {
        icon.classList.toggle("bi-eye", !isPassword);
        icon.classList.toggle("bi-eye-slash", isPassword);
      }
    });
  });
});
