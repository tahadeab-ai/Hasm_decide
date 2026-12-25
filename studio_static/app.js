async function loadBench() {
  const res = await fetch("benchmarks.json");
  const data = await res.json();

  const cards = document.getElementById("pack-cards");
  cards.innerHTML = data.packs.map(p => `
    <div class="card">
      <h3>${p.name}</h3>
      <p>${p.description}</p>
      <p><strong>Repo:</strong> <code>${p.hf_repo}</code></p>
      <p><strong>Format:</strong> <code>${p.format}</code> · <strong>Size:</strong> ${p.size_mb} MB</p>
      <p><strong>CPU p50:</strong> ${p.cpu_p50_ms} ms</p>
    </div>
  `).join("");

  const tbody = document.querySelector("#bench-table tbody");
  tbody.innerHTML = data.rows.map(r => `
    <tr>
      <td><code>${r.label}</code></td>
      <td>${r.acc}</td>
      <td>${r.macro_f1}</td>
      <td>${r.ece}</td>
      <td>${r.far}</td>
      <td>${r.msa}</td>
      <td>${r.yemeni}</td>
      <td>${r.format}</td>
    </tr>
  `).join("");
}

function updateGate() {
  const tier = Number(document.getElementById("sim-tier").value);
  const abst = document.getElementById("sim-abstain").value === "true";
  const svOk = document.getElementById("sim-sv").value === "true";
  const conf = document.getElementById("sim-conf").value;
  document.getElementById("sim-conf-val").textContent = conf;

  let action = "BLOCK", verdict = "BLOCK_DESTRUCTIVE", reason = "destructive_action_blocked_by_policy";
  if (!svOk) {
    action = "BLOCK"; verdict = "ABSTAIN_REVIEW"; reason = "state_version_mismatch";
  } else if (abst) {
    action = "CONFIRM"; verdict = "ABSTAIN_REVIEW"; reason = "abstained_requires_human_review";
  } else if (tier === 0) {
    action = "EXECUTE"; verdict = "ALLOW_READ_ONLY"; reason = "read_only_verified_action_allowed";
  } else if (tier === 1) {
    action = "DRY_RUN"; verdict = "ALLOW_DRY_RUN_ONLY"; reason = "reversible_action_restricted_to_dry_run";
  } else if (tier === 2) {
    action = "CONFIRM"; verdict = "REQUIRE_EXPLICIT_APPROVAL"; reason = "mutating_action_requires_explicit_approval";
  }

  const el = document.getElementById("sim-result");
  el.className = `sim-result act-${action}`;
  el.textContent = `Action: ${action} | PermissionVerdict: ${verdict} | Reason: ${reason} | (Confidence ${conf} IGNORED)`;
}

["sim-tier", "sim-abstain", "sim-sv", "sim-conf"].forEach(id => {
  document.getElementById(id).addEventListener("input", updateGate);
});
loadBench();
updateGate();
