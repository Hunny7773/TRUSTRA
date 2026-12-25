import { useEffect, useMemo, useState, type FormEvent, type ReactNode } from "react";
import {
  analyzeEvent, ApiError, clearStoredSession, createUser, enrollBaseline, getAccount, getAccountSessions,
  getAlerts, getAnalystAccounts, getAuditEntries, getBaseline, getBaselineVersions, getEvents,
  getAnalysisOperations, getHealth, getModel, getUserEvents, getUsers, login, logout, provisionAccount,
  retryAnalysisJobs, revokeAccountSessions, updateAlert, updateAnalystAccount, updateUser,
  type AccountSession, type AlertRow, type AnalystAccount, type AnalysisOperations, type AuditEntry, type Baseline,
  type BaselineVersion, type DirectoryAccount, type EventRow,
  type HealthResponse, type ModelResponse, type Page, type UserRow,
} from "./api/trustra";

type PageId = "overview" | "users" | "events" | "assessments" | "alerts" | "baselines" | "model" | "access" | "audit" | "settings";
const NAV: { group: string; id: PageId; label: string; icon: string; admin?: boolean; analyst?: boolean }[] = [
  { group: "OPERATIONS", id: "overview", label: "Security overview", icon: "grid" },
  { group: "OPERATIONS", id: "users", label: "Monitored users", icon: "users" },
  { group: "OPERATIONS", id: "events", label: "Event activity", icon: "activity" },
  { group: "OPERATIONS", id: "assessments", label: "Risk assessments", icon: "chart" },
  { group: "OPERATIONS", id: "alerts", label: "Alerts", icon: "shield" },
  { group: "OPERATIONS", id: "baselines", label: "Behavioral baselines", icon: "layers" },
  { group: "PLATFORM", id: "model", label: "Model runtime", icon: "cpu" },
  { group: "GOVERNANCE", id: "access", label: "Analyst access", icon: "key", admin: true },
  { group: "GOVERNANCE", id: "audit", label: "Audit activity", icon: "list", analyst: true },
  { group: "GOVERNANCE", id: "settings", label: "Account settings", icon: "settings" },
];

const PAGE_TITLES: Record<PageId, string> = {
  overview: "Security overview", users: "Monitored users", events: "Event activity", assessments: "Risk assessments",
  alerts: "Alert management", baselines: "Behavioral baselines", model: "Model runtime", access: "Analyst access",
  audit: "Audit activity", settings: "Account settings",
};
const formatDate = (value?: string | null) => value ? new Date(value).toLocaleString([], { dateStyle: "medium", timeStyle: "short" }) : "—";
const shortDate = (value: string) => new Date(value).toLocaleDateString([], { month: "short", day: "numeric" });
const scoreText = (value?: number | null) => value == null ? "—" : value.toFixed(3);

export default function App() {
  const [account, setAccount] = useState<AnalystAccount | null>(null);
  const [sessionChecking, setSessionChecking] = useState(() => Boolean(localStorage.getItem("trustra_access_token")));
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [authError, setAuthError] = useState("");
  const [authBusy, setAuthBusy] = useState(false);
  const [page, setPage] = useState<PageId>("overview");
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [model, setModel] = useState<ModelResponse | null>(null);
  const [operations, setOperations] = useState<AnalysisOperations | null>(null);
  const [usersPage, setUsersPage] = useState<Page<UserRow> | null>(null);
  const [eventsPage, setEventsPage] = useState<Page<EventRow> | null>(null);
  const [alerts, setAlerts] = useState<AlertRow[]>([]);
  const [alertRows, setAlertRows] = useState<AlertRow[]>([]);
  const [userPage, setUserPage] = useState(1);
  const [eventPage, setEventPage] = useState(1);
  const [userStatus, setUserStatus] = useState("");
  const [userSortKey, setUserSortKey] = useState<"created_at" | "name" | "status" | "last_seen_at">("name");
  const [userSortAsc, setUserSortAsc] = useState(true);
  const [alertStatus, setAlertStatus] = useState("");
  const [userSearch, setUserSearch] = useState("");
  const [eventSearch, setEventSearch] = useState("");
  const [eventUserFilter, setEventUserFilter] = useState("");
  const [eventTypeFilter, setEventTypeFilter] = useState("");
  const [eventIdFilter, setEventIdFilter] = useState("");
  const [alertSearch, setAlertSearch] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const [selectedUser, setSelectedUser] = useState<UserRow | null>(null);
  const [userEvents, setUserEvents] = useState<Page<EventRow> | null>(null);
  const [selectedBaseline, setSelectedBaseline] = useState<Baseline | null>(null);
  const [baselineVersions, setBaselineVersions] = useState<BaselineVersion[]>([]);
  const [baselineUserId, setBaselineUserId] = useState("");
  const [baselineEventPage, setBaselineEventPage] = useState(1);
  const [baselineUserPage, setBaselineUserPage] = useState(1);
  const [baselineUsersPage, setBaselineUsersPage] = useState<Page<UserRow> | null>(null);
  const [accountsPage, setAccountsPage] = useState<Page<DirectoryAccount> | null>(null);
  const [accountPage, setAccountPage] = useState(1);
  const [accountsLoading, setAccountsLoading] = useState(false);
  const [auditEntriesPage, setAuditEntriesPage] = useState<Page<AuditEntry> | null>(null);
  const [auditPage, setAuditPage] = useState(1);
  const [auditSearch, setAuditSearch] = useState("");
  const [auditLoading, setAuditLoading] = useState(false);
  const [sessionAccount, setSessionAccount] = useState<DirectoryAccount | null>(null);
  const [accountSessions, setAccountSessions] = useState<AccountSession[]>([]);
  const [sessionLoading, setSessionLoading] = useState(false);
  const [selectedEvent, setSelectedEvent] = useState<EventRow | null>(null);
  const [analysisBusy, setAnalysisBusy] = useState(false);
  const [retryBusy, setRetryBusy] = useState(false);
  const [createUserOpen, setCreateUserOpen] = useState(false);
  const [newUser, setNewUser] = useState({ external_id: "", name: "", email: "" });
  const [provisionForm, setProvisionForm] = useState({ email: "", password: "", role: "analyst" as AnalystAccount["role"] });
  const [baselineSelection, setBaselineSelection] = useState<string[]>([]);
  const [baselineReason, setBaselineReason] = useState("");
  const [baselineReviewedAsNormal, setBaselineReviewedAsNormal] = useState(false);

  useEffect(() => {
    let active = true;
    if (!localStorage.getItem("trustra_access_token")) return;
    getAccount().then((value) => { if (active) setAccount(value); }).catch((err: unknown) => {
      if (!active) return;
      if (err instanceof ApiError && (err.status === 401 || err.status === 403)) {
        clearStoredSession();
        setAuthError(err.message);
      } else {
        setAuthError(messageOf(err));
      }
    }).finally(() => { if (active) setSessionChecking(false); });
    return () => { active = false; };
  }, []);

  useEffect(() => {
    if (!account) return;
    let active = true;
    Promise.all([getHealth(), getModel(), getUsers(1), getEvents(1), getAlerts()]).then(([h, m, u, e, a]) => {
      if (!active) return;
      setHealth(h); setModel(m); setUsersPage(u); setEventsPage(e); setAlerts(a); setAlertRows(a);
    }).catch((err: unknown) => { if (active) setError(messageOf(err)); });
    getAnalysisOperations().then((value) => { if (active) setOperations(value); }).catch(() => { if (active) setOperations(null); });
    return () => { active = false; };
  }, [account]);

  useEffect(() => {
    if (!account) return;
    let active = true;
    const refresh = async () => {
      try {
        const [nextHealth, nextModel] = await Promise.all([getHealth(), getModel()]);
        if (!active) return;
        setHealth(nextHealth); setModel(nextModel);
        getAnalysisOperations().then((value) => { if (active) setOperations(value); }).catch(() => { if (active) setOperations(null); });
        if (page === "events" || page === "assessments") {
          const nextEvents = await getEvents(eventPage, { user: eventUserFilter, type: eventTypeFilter, eventId: eventIdFilter, assessed: page === "assessments" });
          if (active) setEventsPage(nextEvents);
        }
        if (page === "overview" || page === "alerts") {
          const nextAlerts = await getAlerts(alertStatus);
          if (active) setAlertRows(nextAlerts);
          const allAlerts = await getAlerts();
          if (active) setAlerts(allAlerts);
        }
      } catch (err) { if (active) setError(messageOf(err)); }
    };
    const interval = window.setInterval(() => void refresh(), 15000);
    return () => { active = false; window.clearInterval(interval); };
  }, [account, alertStatus, eventIdFilter, eventPage, eventTypeFilter, eventUserFilter, page]);

  useEffect(() => {
    if (!account || page !== "users") return;
    let active = true;
    const timer = window.setTimeout(() => {
      getUsers(userPage, userStatus, userSearch, userSortKey, userSortAsc ? "asc" : "desc")
        .then((result) => { if (active) setUsersPage(result); })
        .catch((err: unknown) => { if (active) setError(messageOf(err)); });
    }, userSearch ? 180 : 0);
    return () => { active = false; window.clearTimeout(timer); };
  }, [account, page, userPage, userStatus, userSearch, userSortKey, userSortAsc]);

  useEffect(() => {
    if (!account || (page !== "events" && page !== "assessments")) return;
    getEvents(eventPage, { user: eventUserFilter, type: eventTypeFilter, eventId: eventIdFilter, assessed: page === "assessments" }).then(setEventsPage).catch((err: unknown) => setError(messageOf(err)));
  }, [account, page, eventPage, eventUserFilter, eventTypeFilter, eventIdFilter]);

  useEffect(() => {
    if (!account || page !== "alerts") return;
    getAlerts(alertStatus).then(setAlertRows).catch((err: unknown) => setError(messageOf(err)));
  }, [account, page, alertStatus]);

  useEffect(() => {
    if (!account || page !== "baselines" || !baselineUserId) return;
    getUserEvents(baselineUserId, baselineEventPage).then(setUserEvents).catch((err: unknown) => setError(messageOf(err)));
  }, [account, page, baselineUserId, baselineEventPage]);

  useEffect(() => {
    if (!account || page !== "baselines") return;
    getUsers(baselineUserPage).then(setBaselineUsersPage).catch((err: unknown) => setError(messageOf(err)));
  }, [account, page, baselineUserPage]);

  useEffect(() => {
    if (!account || page !== "access" || account.role !== "admin") return;
    let active = true;
    getAnalystAccounts(accountPage).then((result) => { if (active) setAccountsPage(result); })
      .catch((err: unknown) => { if (active) setError(messageOf(err)); })
      .finally(() => { if (active) setAccountsLoading(false); });
    return () => { active = false; };
  }, [account, page, accountPage]);

  useEffect(() => {
    if (!account || page !== "audit" || account.role === "viewer") return;
    let active = true;
    getAuditEntries(auditPage).then((result) => { if (active) setAuditEntriesPage(result); })
      .catch((err: unknown) => { if (active) setError(messageOf(err)); })
      .finally(() => { if (active) setAuditLoading(false); });
    return () => { active = false; };
  }, [account, page, auditPage]);

  useEffect(() => {
    if (!notice) return;
    const timeout = window.setTimeout(() => setNotice(""), 4200);
    return () => window.clearTimeout(timeout);
  }, [notice]);

  const apiOnline = health?.status === "ok";
  const openAlerts = alerts.filter((alert) => alert.status === "open").length;
  const visibleUsers = usersPage?.items ?? [];
  const visibleEvents = useMemo(() => (eventsPage?.items ?? []).filter((event) => {
    const query = eventSearch.trim().toLowerCase();
    return !query || `${event.user_external_id} ${event.event_type} ${event.source} ${event.ip_address ?? ""} ${event.city ?? ""}`.toLowerCase().includes(query);
  }), [eventsPage, eventSearch]);
  const visibleAlerts = useMemo(() => alertRows.filter((alert) => `${alert.title} ${alert.user_id} ${alert.event_type} ${alert.description}`.toLowerCase().includes(alertSearch.trim().toLowerCase())), [alertRows, alertSearch]);

  async function submitLogin(event: FormEvent) {
    event.preventDefault(); setAuthBusy(true); setAuthError("");
    try { setAccount(await login(email, password)); setPassword(""); }
    catch (err) { setAuthError(messageOf(err)); }
    finally { setAuthBusy(false); }
  }

  async function signOut() {
    try { await logout(); } catch { clearStoredSession(); }
    setAccount(null); setPage("overview"); setNotice("Signed out successfully.");
  }

  async function openUser(user: UserRow) {
    setSelectedUser(user); setUserEvents(null); setSelectedBaseline(null); setBaselineVersions([]);
    try {
      const [history, baseline, versions] = await Promise.all([getUserEvents(user.external_id), getBaseline(user.external_id), getBaselineVersions(user.external_id)]);
      setUserEvents(history); setSelectedBaseline(baseline); setBaselineVersions(versions);
    } catch (err) { setError(messageOf(err)); }
  }

  async function chooseBaselineUser(id: string) {
    setBaselineUserId(id); setBaselineEventPage(1); setBaselineSelection([]); setBaselineReason(""); setBaselineReviewedAsNormal(false);
    if (!id) { setSelectedBaseline(null); setBaselineVersions([]); setUserEvents(null); return; }
    try {
      const [baseline, versions, history] = await Promise.all([getBaseline(id), getBaselineVersions(id), getUserEvents(id)]);
      setSelectedBaseline(baseline); setBaselineVersions(versions); setUserEvents(history);
    } catch (err) { setError(messageOf(err)); }
  }

  async function handleAnalyze(event: EventRow) {
    setAnalysisBusy(true); setError("");
    try {
      const result = await analyzeEvent(event.id);
      const refreshed = await getEvents(eventPage, { user: eventUserFilter, type: eventTypeFilter, eventId: eventIdFilter });
      setEventsPage(refreshed);
      const updated = refreshed.items.find((item) => item.id === event.id) ?? event;
      setSelectedEvent(updated);
      setNotice(`Assessment ${result.decision.toLowerCase()} · score ${result.hybrid_score.toFixed(3)}.`);
    } catch (err) { setError(messageOf(err)); }
    finally { setAnalysisBusy(false); }
  }

  async function handleAlertStatus(alert: AlertRow, status: "acknowledged" | "resolved") {
    if (status === "resolved" && !window.confirm(`Resolve “${alert.title}”?`)) return;
    try {
      const updated = await updateAlert(alert.id, status);
      setAlerts((current) => current.map((row) => row.id === updated.id ? updated : row));
      setAlertRows((current) => current.map((row) => row.id === updated.id ? updated : row).filter((row) => !alertStatus || row.status === alertStatus));
      setNotice(`Alert ${status}.`);
    } catch (err) { setError(messageOf(err)); }
  }

  async function handleCreateUser(event: FormEvent) {
    event.preventDefault(); setBusy(true); setError("");
    try {
      await createUser({ external_id: newUser.external_id.trim(), name: newUser.name.trim(), email: newUser.email.trim() || undefined });
      setCreateUserOpen(false); setNewUser({ external_id: "", name: "", email: "" });
      setUsersPage(await getUsers(userPage, userStatus, userSearch, userSortKey, userSortAsc ? "asc" : "desc")); setNotice("Monitored user created.");
    } catch (err) { setError(messageOf(err)); }
    finally { setBusy(false); }
  }

  async function handleProvision(event: FormEvent) {
    event.preventDefault(); setBusy(true); setError("");
    try {
      const created = await provisionAccount(provisionForm);
      setProvisionForm({ email: "", password: "", role: "analyst" });
      setAccountsPage(await getAnalystAccounts(accountPage));
      setNotice(`${created.role} account provisioned for ${created.email}.`);
    } catch (err) { setError(messageOf(err)); }
    finally { setBusy(false); }
  }

  function navigatePage(nextPage: PageId) {
    if (nextPage !== page && nextPage === "access") setAccountsLoading(true);
    if (nextPage !== page && nextPage === "audit") setAuditLoading(true);
    setPage(nextPage);
  }

  async function handleAccountUpdate(target: DirectoryAccount, input: Partial<Pick<DirectoryAccount, "role" | "status">>) {
    const change = input.role ? `change ${target.email}'s role to ${input.role}` : `set ${target.email} ${input.status === "inactive" ? "inactive" : "active"}`;
    if (!window.confirm(`Confirm that you want to ${change}?`)) return;
    setBusy(true); setError("");
    try {
      await updateAnalystAccount(target.id, input);
      setAccountsPage(await getAnalystAccounts(accountPage));
      setNotice("Analyst account updated.");
    } catch (err) { setError(messageOf(err)); }
    finally { setBusy(false); }
  }

  async function handleOpenSessions(target: DirectoryAccount) {
    setSessionAccount(target); setAccountSessions([]); setSessionLoading(true);
    try { setAccountSessions((await getAccountSessions(target.id)).items); }
    catch (err) { setError(messageOf(err)); }
    finally { setSessionLoading(false); }
  }

  async function handleRevokeSessions(target: DirectoryAccount) {
    if (!window.confirm(`Revoke all active sessions for ${target.email}? They will need to sign in again.`)) return;
    setBusy(true); setError("");
    try {
      const result = await revokeAccountSessions(target.id);
      setAccountsPage(await getAnalystAccounts(accountPage));
      setSessionAccount((current) => current?.id === target.id ? { ...current, active_sessions: 0 } : current);
      if (sessionAccount?.id === target.id) setAccountSessions((await getAccountSessions(target.id)).items);
      setNotice(`${result.revoked_sessions} active session${result.revoked_sessions === 1 ? "" : "s"} revoked.`);
    } catch (err) { setError(messageOf(err)); }
    finally { setBusy(false); }
  }

  async function handleBaselineEnroll(event: FormEvent) {
    event.preventDefault();
    if (!baselineUserId || baselineSelection.length === 0 || !baselineReviewedAsNormal) return;
    if (!window.confirm(`Confirm ${baselineSelection.length} selected event${baselineSelection.length === 1 ? "" : "s"} as normal and approve them for this baseline?`)) return;
    setBusy(true); setError("");
    try {
      const enrolled = await enrollBaseline(baselineUserId, baselineSelection, baselineReason.trim(), true);
      const versions = await getBaselineVersions(baselineUserId);
      setSelectedBaseline(enrolled); setBaselineVersions(versions); setBaselineSelection([]); setBaselineReason(""); setBaselineReviewedAsNormal(false);
      setNotice(`Baseline version ${enrolled.version ?? "—"} saved. ${enrolled.drift_detected ? "Drift detected; review the change." : ""}`);
    } catch (err) { setError(messageOf(err)); }
    finally { setBusy(false); }
  }

  async function handleRetryJobs() {
    setRetryBusy(true); setError("");
    try {
      const result = await retryAnalysisJobs(5, true);
      const [nextOps, nextEvents, nextAlerts] = await Promise.all([
        getAnalysisOperations(),
        getEvents(eventPage, { user: eventUserFilter, type: eventTypeFilter, eventId: eventIdFilter }),
        getAlerts(alertStatus),
      ]);
      setOperations(nextOps); setEventsPage(nextEvents); setAlertRows(nextAlerts);
      setNotice(`Job batch run: ${result.completed} completed, ${result.requeued} requeued, ${result.failed} failed.`);
    } catch (err) { setError(messageOf(err)); }
    finally { setRetryBusy(false); }
  }

  const activeNav = NAV.filter((item) => (!item.admin || account?.role === "admin") && (!item.analyst || account?.role !== "viewer"));
  if (sessionChecking) return <div className="session-screen"><div className="loader-mark"><Icon name="shield" /></div><span>Checking analyst session</span></div>;
  if (!account) return <LoginScreen email={email} password={password} error={authError} busy={authBusy} onEmail={setEmail} onPassword={setPassword} onSubmit={submitLogin} />;

  const renderPage = (): ReactNode => {
    switch (page) {
      case "overview": return <Overview health={health} model={model} operations={operations} users={usersPage} events={eventsPage} alerts={alerts} openAlerts={openAlerts} accountRole={account.role} retryBusy={retryBusy} onRetryJobs={() => void handleRetryJobs()} onNavigate={navigatePage} onEvent={setSelectedEvent} />;
      case "users": return <UsersView users={visibleUsers} total={usersPage?.total ?? 0} page={userPage} pageSize={usersPage?.page_size ?? 50} status={userStatus} search={userSearch} sortKey={userSortKey} sortAscending={userSortAsc} role={account.role} onStatus={(value) => { setUserStatus(value); setUserPage(1); }} onSearch={(value) => { setUserSearch(value); setUserPage(1); }} onSort={(key) => { if (userSortKey === key) setUserSortAsc((value) => !value); else { setUserSortKey(key); setUserSortAsc(true); } setUserPage(1); }} onPage={setUserPage} onOpen={openUser} onDeactivate={async (user) => {
        if (!window.confirm(`Deactivate monitored user ${user.name}?`)) return;
        try { await updateUser(user.external_id, { status: "inactive" }); setUsersPage(await getUsers(userPage, userStatus, userSearch, userSortKey, userSortAsc ? "asc" : "desc")); setNotice("Monitored user deactivated."); }
        catch (err) { setError(messageOf(err)); }
      }} />;
      case "events": return <EventsView rows={visibleEvents} total={eventsPage?.total ?? 0} page={eventPage} pageSize={eventsPage?.page_size ?? 50} search={eventSearch} userFilter={eventUserFilter} typeFilter={eventTypeFilter} eventIdFilter={eventIdFilter} onSearch={(value) => { setEventSearch(value); setEventIdFilter(""); }} onUserFilter={(value) => { setEventUserFilter(value); setEventIdFilter(""); setEventPage(1); }} onTypeFilter={(value) => { setEventTypeFilter(value); setEventIdFilter(""); setEventPage(1); }} onClearEventFilter={() => { setEventIdFilter(""); setEventPage(1); }} onPage={setEventPage} onOpen={setSelectedEvent} />;
      case "assessments": return <AssessmentView rows={eventsPage?.items ?? []} total={eventsPage?.total ?? 0} page={eventPage} pageSize={eventsPage?.page_size ?? 50} onPage={setEventPage} onOpen={setSelectedEvent} onInvestigate={() => setPage("events")} />;
      case "alerts": return <AlertsView rows={visibleAlerts} status={alertStatus} search={alertSearch} role={account.role} onStatus={setAlertStatus} onSearch={setAlertSearch} onChange={handleAlertStatus} onEvent={(alert) => {
        setEventSearch(""); setEventUserFilter(""); setEventTypeFilter(""); setEventIdFilter(alert.event_id); setEventPage(1); setPage("events");
      }} />;
      case "baselines": return <BaselinesView users={baselineUsersPage?.items ?? []} usersTotal={baselineUsersPage?.total ?? 0} usersPage={baselineUserPage} usersPageSize={baselineUsersPage?.page_size ?? 50} selectedId={baselineUserId} baseline={selectedBaseline} versions={baselineVersions} events={userEvents?.items ?? []} eventTotal={userEvents?.total ?? 0} eventPage={baselineEventPage} eventPageSize={userEvents?.page_size ?? 50} selectedEvents={baselineSelection} reason={baselineReason} reviewedAsNormal={baselineReviewedAsNormal} role={account.role} busy={busy} onSelect={chooseBaselineUser} onUsersPage={setBaselineUserPage} onEventPage={setBaselineEventPage} onToggle={(id) => setBaselineSelection((current) => current.includes(id) ? current.filter((value) => value !== id) : [...current, id])} onReason={setBaselineReason} onReviewedAsNormal={setBaselineReviewedAsNormal} onSubmit={handleBaselineEnroll} />;
      case "model": return <ModelView health={health} model={model} />;
      case "access": return <AccessView account={account} form={provisionForm} accounts={accountsPage} page={accountPage} busy={busy} loading={accountsLoading} onChange={setProvisionForm} onSubmit={handleProvision} onPage={(next) => { setAccountsLoading(true); setAccountPage(next); }} onUpdate={handleAccountUpdate} onOpenSessions={handleOpenSessions} />;
      case "audit": return <AuditView account={account} entries={auditEntriesPage} page={auditPage} search={auditSearch} loading={auditLoading} onPage={(next) => { setAuditLoading(true); setAuditPage(next); }} onSearch={setAuditSearch} />;
      case "settings": return <SettingsView account={account} onSignOut={signOut} />;
    }
  };

  const groups = [...new Set(activeNav.map((item) => item.group))];
  return <div className="app-shell">
    <aside className="sidebar">
      <div className="brand"><div className="brand-symbol"><Icon name="shield" /></div><div><strong>TRUSTRA</strong><small>THREAT INTELLIGENCE</small></div></div>
      <div className="workspace-chip"><span className={`status-dot ${apiOnline ? "online" : "offline"}`} /> <span>{health?.environment === "staging" ? "Staging workspace" : "TRUSTRA workspace"}</span><span className="workspace-version">{health?.version ?? "—"}</span></div>
      <nav aria-label="Main navigation" className="side-nav">
        {groups.map((group) => <div className="nav-group" key={group}><p className="nav-label">{group}</p>{activeNav.filter((item) => item.group === group).map((item) => <button key={item.id} className={`nav-item ${page === item.id ? "active" : ""}`} onClick={() => navigatePage(item.id)}><Icon name={item.icon} /><span>{item.label}</span>{item.id === "alerts" && openAlerts > 0 && <span className="nav-count">{openAlerts}</span>}</button>)}</div>)}
      </nav>
      <div className="sidebar-footer"><div className="sidebar-account"><div className="avatar">{account.email.slice(0, 1).toUpperCase()}</div><div className="account-meta"><strong>{account.email}</strong><span>{account.role}</span></div><button aria-label="Sign out" title="Sign out" className="icon-button" onClick={() => void signOut()}><Icon name="logout" /></button></div><div className="runtime-foot"><span className={`status-dot ${health?.model_loaded ? "online" : "offline"}`} />Model runtime <span>{health?.model_loaded ? "Ready" : "Unavailable"}</span></div></div>
    </aside>
    <main className="main-shell">
      <header className="topbar"><div className="mobile-brand"><div className="brand-symbol"><Icon name="shield" /></div><strong>TRUSTRA</strong></div><div className="breadcrumb"><span>SECURITY OPERATIONS</span><i />{PAGE_TITLES[page]}</div><div className="top-actions"><span className="top-runtime"><span className={`status-dot ${apiOnline ? "online" : "offline"}`} />{apiOnline ? "API ONLINE" : "API UNAVAILABLE"}</span><span className="top-user">{account.email}</span><button className="icon-button top-signout" onClick={() => void signOut()} title="Sign out" aria-label="Sign out"><Icon name="logout" /></button></div></header>
      <section className="content-area"><div className="page-heading"><div><p className="eyebrow">TRUSTRA / OPERATIONS</p><h1>{PAGE_TITLES[page]}</h1></div>{page === "users" && account.role === "admin" && <button className="button button-primary" onClick={() => setCreateUserOpen(true)}><Icon name="plus" />Add monitored user</button>}</div>
        {error && <div className="feedback feedback-error" role="alert"><Icon name="warning" /><span>{error}</span><button onClick={() => setError("")} aria-label="Dismiss error"><Icon name="close" /></button></div>}
        {notice && <div className="feedback feedback-success" role="status"><Icon name="check" /><span>{notice}</span><button onClick={() => setNotice("")} aria-label="Dismiss message"><Icon name="close" /></button></div>}
        <div className="page-content" key={page}>{!usersPage && !error ? <LoadingState /> : renderPage()}</div>
      </section>
    </main>
    <nav className="mobile-nav" aria-label="Mobile navigation">{activeNav.map((item) => <button key={item.id} className={page === item.id ? "active" : ""} onClick={() => navigatePage(item.id)}><Icon name={item.icon} /><span>{item.label.replace("Monitored ", "")}</span></button>)}</nav>
    {createUserOpen && <Modal title="Add monitored user" onClose={() => setCreateUserOpen(false)}><form className="form-stack" onSubmit={handleCreateUser}><Field label="External ID"><input required maxLength={128} value={newUser.external_id} onChange={(event) => setNewUser({ ...newUser, external_id: event.target.value })} placeholder="e.g. employee-1042" /></Field><Field label="Display name"><input required maxLength={200} value={newUser.name} onChange={(event) => setNewUser({ ...newUser, name: event.target.value })} placeholder="Name" /></Field><Field label="Email (optional)"><input type="email" value={newUser.email} onChange={(event) => setNewUser({ ...newUser, email: event.target.value })} placeholder="user@company.com" /></Field><div className="form-note">Creates a monitored identity. This is separate from analyst sign-in accounts.</div><div className="modal-actions"><button type="button" className="button button-subtle" onClick={() => setCreateUserOpen(false)}>Cancel</button><button className="button button-primary" disabled={busy}>{busy ? "Creating…" : "Create user"}</button></div></form></Modal>}
    {selectedUser && <UserDrawer user={selectedUser} history={userEvents} baseline={selectedBaseline} versions={baselineVersions} role={account.role} onEvent={setSelectedEvent} onUpdate={async (input) => {
      try {
        const updated = await updateUser(selectedUser.external_id, input);
        setSelectedUser(updated); setUsersPage((current) => current ? { ...current, items: current.items.map((row) => row.id === updated.id ? updated : row) } : current);
        setNotice("Monitored user profile updated.");
        return updated;
      } catch (err) { setError(messageOf(err)); throw err; }
    }} onClose={() => setSelectedUser(null)} onBaseline={() => { setBaselineUserId(selectedUser.external_id); setSelectedUser(null); setPage("baselines"); }} onDeactivate={async () => {
      if (!window.confirm(`Deactivate monitored user ${selectedUser.name}?`)) return;
      try { await updateUser(selectedUser.external_id, { status: "inactive" }); setSelectedUser({ ...selectedUser, status: "inactive" }); setNotice("Monitored user deactivated."); }
      catch (err) { setError(messageOf(err)); }
    }} />}
      {selectedEvent && <EventDrawer event={selectedEvent} busy={analysisBusy} canAnalyze={account.role !== "viewer"} onClose={() => setSelectedEvent(null)} onAnalyze={() => void handleAnalyze(selectedEvent)} />}
      {sessionAccount && <AccountSessionsDrawer account={sessionAccount} sessions={accountSessions} loading={sessionLoading} busy={busy} onClose={() => setSessionAccount(null)} onRevoke={() => void handleRevokeSessions(sessionAccount)} />}
  </div>;
}

function Overview({ health, model, operations, users, events, alerts, openAlerts, accountRole, retryBusy, onRetryJobs, onNavigate, onEvent }: {
  health: HealthResponse | null; model: ModelResponse | null; operations: AnalysisOperations | null; users: Page<UserRow> | null; events: Page<EventRow> | null; alerts: AlertRow[]; openAlerts: number;
  accountRole: AnalystAccount["role"]; retryBusy: boolean; onRetryJobs: () => void; onNavigate: (page: PageId) => void; onEvent: (event: EventRow) => void;
}) {
  const scored = (events?.items ?? []).filter((event) => event.assessment);
  const suspicious = scored.filter((event) => event.assessment?.decision === "ANOMALOUS");
  const isFreshWorkspace = users !== null && users.total === 0 && (events?.total ?? 0) === 0;
  const hasRetryableJobs = (operations?.jobs.queued ?? 0) > 0 || (operations?.jobs.failed ?? 0) > 0;
  const daily = health ? Array.from({ length: 7 }, (_, offset) => {
    const date = new Date(health.timestamp); date.setDate(date.getDate() - (6 - offset));
    const day = date.toDateString();
    return { label: shortDate(date.toISOString()), count: scored.filter((event) => new Date(event.timestamp).toDateString() === day).length };
  }) : [];
  const maxDaily = Math.max(1, ...daily.map((point) => point.count));
  return <div className="stack-lg">
    <div className="overview-intro"><div><h2>Operations at a glance</h2><p>Live posture from the latest records returned by TRUSTRA.</p></div><div className="freshness"><span className={`status-dot ${health?.model_loaded ? "online" : "offline"}`} />{health?.model_loaded ? "Inference service ready" : "Inference service unavailable"}</div></div>
    {isFreshWorkspace && <Panel title="Welcome to TRUSTRA — empty workspace ready" subtitle="No monitored users or events have been ingested into this database yet." action={<button className="button button-primary" onClick={() => onNavigate("users")}>Open monitored users</button>}>
      <div className="status-list">
        <StatusLine label="1. Create monitored user" value="Monitored users → Add monitored user" />
        <StatusLine label="2. Send events & approve baseline" value="POST /events with X-TRUSTRA-Ingestion-Key · approve ≥ 20 normal events" />
        <StatusLine label="3. Inspect risk & sequence evidence" value="Events table → click an analyzed event" />
      </div>
    </Panel>}
    <div className="metric-grid">
      <Metric label="Monitored identities" value={users?.total.toLocaleString() ?? "—"} icon="users" detail="Registered in TRUSTRA" onClick={() => onNavigate("users")} />
      <Metric label="Event records" value={events?.total.toLocaleString() ?? "—"} icon="activity" detail="All stored events" onClick={() => onNavigate("events")} />
      <Metric label="Open alerts" value={String(openAlerts)} icon="shield" detail={`${alerts.length} total returned`} tone={openAlerts ? "amber" : "default"} onClick={() => onNavigate("alerts")} />
      <Metric label="Model runtime" value={model?.model_loaded ? "Ready" : "Unavailable"} icon="cpu" detail={model?.artifact_schema_version ? `Artifact ${model.artifact_schema_version}` : "Artifact status"} tone={model?.model_loaded ? "green" : "red"} onClick={() => onNavigate("model")} />
    </div>
    <div className="overview-grid">
      <Panel title="Scored activity" subtitle={`Assessed records in the latest ${events?.items.length ?? 0} events returned`} action={<button className="text-button" onClick={() => onNavigate("assessments")}>View assessments <Icon name="arrow" /></button>}>
        {scored.length ? <div className="trend-wrap"><div className="trend-summary"><strong>{scored.length}</strong><span>assessed events in current sample</span><span className="trend-legend"><i /> daily assessed activity</span></div><div className="bar-chart" role="img" aria-label="Daily assessed events in the latest event sample">{daily.map((point) => <div key={point.label} className="bar-column"><span>{point.count || ""}</span><div style={{ height: `${Math.max(point.count ? 8 : 3, (point.count / maxDaily) * 100)}%` }} className={point.count ? "bar-fill" : "bar-empty"} /><small>{point.label}</small></div>)}</div><p className="chart-caption">Daily counts are calculated from the latest events returned by the API; no historical trend endpoint is available.</p></div> : <EmptyState title="No assessed events in this sample" detail="Event records appear here after an analyst runs an assessment." action={<button className="button button-secondary" onClick={() => onNavigate("events")}>Review events</button>} />}
      </Panel>
      <Panel title="Detection status" subtitle="Active model configuration"><div className="status-list"><StatusLine label="API service" value={health?.status === "ok" ? "Operational" : health?.database_ready === false ? "Database unavailable" : health?.status === "degraded" ? "Degraded" : "Unavailable"} tone={health?.status === "ok" ? "green" : health?.status === "degraded" ? "amber" : "red"} /><StatusLine label="Artifact loaded" value={model?.model_loaded ? "Yes" : "No"} tone={model?.model_loaded ? "green" : "red"} /><StatusLine label="Fusion threshold" value={model?.fusion?.threshold?.toFixed(2) ?? "—"} /><StatusLine label="RF threshold" value={model?.random_forest?.threshold?.toFixed(2) ?? "—"} /><StatusLine label="Baseline users in artifact" value={model?.baseline_users?.toString() ?? "—"} /><StatusLine label="Service checked" value={health ? formatDate(health.timestamp) : "—"} /></div><button className="button button-secondary full-button" onClick={() => onNavigate("model")}>Runtime details <Icon name="arrow" /></button></Panel>
    </div>
    <Panel
      title="Analysis pipeline"
      subtitle={operations?.analysis_mode === "request_triggered" ? "Low-volume serverless request-triggered analysis · PostgreSQL queue & source telemetry" : "Queue, connected sources, and worker status reported by PostgreSQL"}
      action={accountRole === "admin" && hasRetryableJobs ? <button className="button button-secondary" disabled={retryBusy} onClick={onRetryJobs}>{retryBusy ? "Processing…" : "Process queued / retry failed"}</button> : undefined}
    ><div className="status-list"><StatusLine label="Execution mode" value={operations?.analysis_mode === "request_triggered" ? "Request-triggered (serverless)" : "Background worker"} /><StatusLine label="Waiting for baseline" value={operations?.jobs.pending_baseline.toLocaleString() ?? "Unavailable"} tone={operations?.jobs.pending_baseline ? "amber" : "green"} /><StatusLine label="Queued for analysis" value={operations?.jobs.queued.toLocaleString() ?? "Unavailable"} tone={operations?.jobs.queued ? "amber" : "green"} /><StatusLine label="Currently processing" value={operations?.jobs.processing.toLocaleString() ?? "Unavailable"} /><StatusLine label="Completed jobs" value={operations?.jobs.completed.toLocaleString() ?? "Unavailable"} tone="green" /><StatusLine label="Failed jobs" value={operations?.jobs.failed.toLocaleString() ?? "Unavailable"} tone={operations?.jobs.failed ? "red" : "green"} /><StatusLine label="Excluded events" value={operations?.jobs.excluded.toLocaleString() ?? "Unavailable"} tone={operations?.jobs.excluded ? "amber" : "green"} /><StatusLine label="Active workers" value={operations ? (operations.analysis_mode === "request_triggered" && operations.active_workers.length === 0 ? "0 (on-demand API mode)" : operations.active_workers.length.toString()) : "Unavailable"} tone={operations?.active_workers.length ? "green" : "amber"} /><StatusLine label="Mean / p95 latency" value={operations?.completed_latency_ms.sample_size ? `${operations.completed_latency_ms.average?.toFixed(0)} / ${operations.completed_latency_ms.p95?.toFixed(0)} ms` : "No completed samples"} /><StatusLine label="Last successful ingestion" value={operations?.last_successful_ingestion_at ? formatDate(operations.last_successful_ingestion_at) : "No events received"} /></div>{operations?.connected_sources?.length ? <div className="version-section"><h3>Connected sources</h3>{operations.connected_sources.slice(0, 5).map((item) => <StatusLine key={item.source} label={`${item.source} (${item.event_count.toLocaleString()})`} value={formatDate(item.last_ingested_at)} />)}</div> : null}{operations?.recent_failures?.length ? <div className="version-section"><h3>Recent failed jobs</h3>{operations.recent_failures.slice(0, 3).map((failure) => <StatusLine key={failure.job_id} label={failure.error} value={`Attempts: ${failure.attempts}`} tone="red" />)}</div> : null}</Panel>
    <div className="overview-grid overview-grid-lower"><Panel title="Recent suspicious activity" subtitle="Anomalous assessments in the latest event sample" action={<button className="text-button" onClick={() => onNavigate("assessments")}>All assessments <Icon name="arrow" /></button>}>
      {suspicious.length ? <div className="compact-list">{suspicious.slice(0, 5).map((event) => <button className="activity-row" key={event.id} onClick={() => onEvent(event)}><span className="activity-mark danger"><Icon name="warning" /></span><span className="activity-main"><strong>{event.event_type}</strong><small>{event.user_external_id} · {event.city ?? event.country ?? "Location unavailable"}</small></span><span className="activity-score">{scoreText(event.assessment?.score)}</span><span className="activity-date">{formatDate(event.timestamp)}</span><Icon name="arrow" /></button>)}</div> : <EmptyState title="No anomalous assessments found" detail="This reflects assessed events in the current API sample. Unassessed activity is not included." />}
    </Panel><Panel title="Alert queue" subtitle="Current alerts from the API" action={<button className="text-button" onClick={() => onNavigate("alerts")}>Open queue <Icon name="arrow" /></button>}>{alerts.length ? <div className="compact-list">{alerts.slice(0, 5).map((alert) => <div className="queue-row" key={alert.id}><span className={`severity-dot ${toneFor(alert.severity)}`} /><div className="activity-main"><strong>{alert.title}</strong><small>{alert.user_id} · {alert.event_type}</small></div><Pill tone={toneFor(alert.status)}>{alert.status}</Pill><span className="queue-score">{scoreText(alert.score)}</span></div>)}</div> : <EmptyState title="No alerts returned" detail="Alerts are created when a stored event assessment is anomalous." />}</Panel></div>
  </div>;
}

function UsersView({ users, total, page, pageSize, status, search, sortKey, sortAscending, role, onStatus, onSearch, onSort, onPage, onOpen, onDeactivate }: {
  users: UserRow[]; total: number; page: number; pageSize: number; status: string; search: string;
  sortKey: "created_at" | "name" | "status" | "last_seen_at"; sortAscending: boolean; role: AnalystAccount["role"];
  onStatus: (value: string) => void; onSearch: (value: string) => void; onSort: (key: "name" | "status" | "last_seen_at") => void;
  onPage: (value: number) => void; onOpen: (user: UserRow) => void; onDeactivate: (user: UserRow) => void;
}) {
  const sortButton = (label: string, key: "name" | "status" | "last_seen_at") => <button className="sort-button" onClick={() => onSort(key)}>{label}{sortKey === key ? (sortAscending ? " ↑" : " ↓") : ""}</button>;
  return <div className="stack-md"><div className="view-toolbar"><div className="toolbar-copy"><strong>{total.toLocaleString()} monitored identities</strong><span>Search, status filter, and sorting apply across the full database.</span></div><div className="toolbar-controls"><SearchBox value={search} onChange={onSearch} placeholder="Search name, ID, email" /><select value={status} onChange={(event) => { onStatus(event.target.value); onPage(1); }} aria-label="Filter by status"><option value="">All statuses</option><option value="active">Active</option><option value="inactive">Inactive</option></select></div></div>
    <Panel flush><div className="table-scroll"><table><thead><tr><th>{sortButton("Identity", "name")}</th><th>External ID</th><th>{sortButton("Status", "status")}</th><th>{sortButton("Last activity", "last_seen_at")}</th><th>Created</th><th /></tr></thead><tbody>{users.map((user) => <tr key={user.id} onClick={() => onOpen(user)} className="clickable-row"><td><div className="cell-primary">{user.name}</div><div className="cell-secondary">{user.email ?? "No email on record"}</div></td><td className="mono">{user.external_id}</td><td><Pill tone={user.status === "active" ? "green" : "muted"}>{user.status}</Pill></td><td>{formatDate(user.last_seen_at)}</td><td>{formatDate(user.created_at)}</td><td><div className="row-actions"><button className="text-button" onClick={(event) => { event.stopPropagation(); onOpen(user); }}>Profile</button>{role === "admin" && user.status === "active" && <button className="text-button danger-text" onClick={(event) => { event.stopPropagation(); onDeactivate(user); }}>Deactivate</button>}</div></td></tr>)}</tbody></table>{!users.length && <EmptyState title="No monitored users found" detail={search || status ? "Try another search or status filter." : "Create a monitored user to start reviewing activity."} />}</div><Pagination page={page} pageSize={pageSize} total={total} onPage={onPage} /></Panel>
  </div>;
}

function EventsView({ rows, total, page, pageSize, search, userFilter, typeFilter, eventIdFilter, onSearch, onUserFilter, onTypeFilter, onClearEventFilter, onPage, onOpen }: {
  rows: EventRow[]; total: number; page: number; pageSize: number; search: string; userFilter: string; typeFilter: string; eventIdFilter: string;
  onSearch: (value: string) => void; onUserFilter: (value: string) => void; onTypeFilter: (value: string) => void;
  onClearEventFilter: () => void; onPage: (value: number) => void; onOpen: (event: EventRow) => void;
}) {
  const eventTypes = [...new Set(rows.map((event) => event.event_type))].sort();
  return <div className="stack-md"><div className="view-toolbar"><div className="toolbar-copy"><strong>{total.toLocaleString()} event records</strong><span>Newest events first · user and event type filters apply through the API.</span>{eventIdFilter && <span className="mono">Related event: {eventIdFilter} <button className="text-button" onClick={onClearEventFilter}>Clear</button></span>}</div><div className="toolbar-controls"><input aria-label="Filter by monitored user ID" value={userFilter} onChange={(event) => onUserFilter(event.target.value)} placeholder="User ID" /><select aria-label="Filter by event type" value={typeFilter} onChange={(event) => onTypeFilter(event.target.value)}><option value="">All event types</option>{eventTypes.map((type) => <option key={type} value={type}>{type}</option>)}</select><SearchBox value={search} onChange={onSearch} placeholder="Search current page" /></div></div><Panel flush><div className="table-scroll"><table><thead><tr><th>Timestamp</th><th>Monitored identity</th><th>Event</th><th>Source</th><th>Origin</th><th>Outcome</th><th>Assessment</th><th>Analysis state</th></tr></thead><tbody>{rows.map((event) => <tr key={event.id} onClick={() => onOpen(event)} className="clickable-row"><td>{formatDate(event.timestamp)}</td><td className="mono">{event.user_external_id}</td><td><span className="cell-primary">{event.event_type}</span><span className="cell-secondary">{event.device_id ?? "Device not supplied"}</span></td><td>{event.source}</td><td>{[event.city, event.country].filter(Boolean).join(", ") || event.ip_address || "—"}</td><td><Pill tone={event.success ? "green" : "red"}>{event.success ? "Success" : "Failed"}</Pill></td><td>{event.assessment ? <Pill tone={event.assessment.decision === "ANOMALOUS" ? "red" : "green"}>{event.assessment.decision}</Pill> : <span className="muted-text">Not assessed</span>}</td><td><Pill tone={event.analysis_status === "completed" ? "green" : event.analysis_status === "failed" ? "red" : event.analysis_status === "excluded" ? "muted" : "amber"}>{event.analysis_status?.replaceAll("_", " ") ?? "No job"}</Pill>{event.analysis_detail && <span className="cell-secondary">{event.analysis_detail}</span>}</td></tr>)}</tbody></table>{!rows.length && <EmptyState title="No events match these filters" detail="Try another identity, event type, source, or IP address." />}</div><Pagination page={page} pageSize={pageSize} total={total} onPage={onPage} /></Panel></div>;
}

function AssessmentView({ rows, total, page, pageSize, onPage, onOpen, onInvestigate }: { rows: EventRow[]; total: number; page: number; pageSize: number; onPage: (page: number) => void; onOpen: (event: EventRow) => void; onInvestigate: () => void }) {
  const assessed = [...rows].sort((a, b) => new Date(b.timestamp).getTime() - new Date(a.timestamp).getTime());
  return <div className="stack-md"><div className="section-note"><Icon name="info" /><p>Only events with a stored risk assessment are included. The event service applies this filter before pagination, so page counts reflect assessed activity.</p></div><div className="view-toolbar"><div className="toolbar-copy"><strong>{assessed.length} assessed events on page {page}</strong><span>Risk score and explanation are supplied by the stored event assessment.</span></div><button className="button button-secondary" onClick={onInvestigate}>Investigate event activity</button></div><Panel flush><div className="table-scroll"><table><thead><tr><th>Time</th><th>User</th><th>Event</th><th>Decision</th><th>Risk level</th><th>Hybrid score</th><th>Explanation</th></tr></thead><tbody>{assessed.map((event) => <tr key={event.id} onClick={() => onOpen(event)} className="clickable-row"><td>{formatDate(event.timestamp)}</td><td className="mono">{event.user_external_id}</td><td>{event.event_type}</td><td><Pill tone={event.assessment?.decision === "ANOMALOUS" ? "red" : "green"}>{event.assessment?.decision}</Pill></td><td>{event.assessment?.risk_level ?? "—"}</td><td className="score-cell">{scoreText(event.assessment?.score)}</td><td className="reason-cell">{event.assessment?.reasons.join(" · ") || "No explanation supplied"}</td></tr>)}</tbody></table>{!assessed.length && <EmptyState title="No risk assessments found" detail="Events are included after an analyst successfully runs an assessment." action={<button className="button button-secondary" onClick={onInvestigate}>Open events</button>} />}</div><Pagination page={page} pageSize={pageSize} total={total} onPage={onPage} /></Panel></div>;
}

function AlertsView({ rows, status, search, role, onStatus, onSearch, onChange, onEvent }: {
  rows: AlertRow[]; status: string; search: string; role: AnalystAccount["role"]; onStatus: (value: string) => void; onSearch: (value: string) => void;
  onChange: (alert: AlertRow, status: "acknowledged" | "resolved") => void; onEvent: (alert: AlertRow) => void;
}) {
  return <div className="stack-md"><div className="view-toolbar"><div className="toolbar-copy"><strong>{rows.length} alerts returned</strong><span>Alert status is managed against the TRUSTRA API.</span></div><div className="toolbar-controls"><SearchBox value={search} onChange={onSearch} placeholder="Search alerts, users, events" /><select value={status} onChange={(event) => onStatus(event.target.value)} aria-label="Filter alerts"><option value="">All statuses</option><option value="open">Open</option><option value="acknowledged">Acknowledged</option><option value="resolved">Resolved</option></select></div></div><div className="alert-list">{rows.map((alert) => <article className="alert-card" key={alert.id}><div className={`alert-severity ${toneFor(alert.severity)}`}><Icon name={alert.severity.toLowerCase() === "high" || alert.severity.toLowerCase() === "critical" ? "warning" : "shield"} /></div><div className="alert-content"><div className="alert-title-line"><h3>{alert.title}</h3><Pill tone={toneFor(alert.status)}>{alert.status}</Pill></div><p className="alert-description">{alert.description || "No event explanation was attached."}</p><div className="alert-meta"><span>{alert.user_id}</span><span>{alert.event_type}</span><span>Score {scoreText(alert.score)}</span><span>Created {formatDate(alert.created_at)}</span></div></div><div className="alert-actions"><button className="button button-subtle" onClick={() => onEvent(alert)}>Find related events</button>{role !== "viewer" && alert.status === "open" && <button className="button button-secondary" onClick={() => onChange(alert, "acknowledged")}>Acknowledge</button>}{role !== "viewer" && alert.status !== "resolved" && <button className="button button-primary" onClick={() => onChange(alert, "resolved")}>Resolve</button>}</div></article>)}{!rows.length && <Panel><EmptyState title="No alerts in this view" detail="No alert records match the selected status and search." /></Panel>}</div></div>;
}

function BaselinesView({ users, usersTotal, usersPage, usersPageSize, selectedId, baseline, versions, events, eventTotal, eventPage, eventPageSize, selectedEvents, reason, reviewedAsNormal, role, busy, onSelect, onUsersPage, onEventPage, onToggle, onReason, onReviewedAsNormal, onSubmit }: {
  users: UserRow[]; usersTotal: number; usersPage: number; usersPageSize: number; selectedId: string; baseline: Baseline | null; versions: BaselineVersion[]; events: EventRow[]; eventTotal: number; eventPage: number; eventPageSize: number; selectedEvents: string[]; reason: string; reviewedAsNormal: boolean; role: AnalystAccount["role"]; busy: boolean;
  onSelect: (id: string) => void; onUsersPage: (page: number) => void; onEventPage: (page: number) => void; onToggle: (id: string) => void; onReason: (value: string) => void; onReviewedAsNormal: (value: boolean) => void; onSubmit: (event: FormEvent) => void;
}) {
  const eligible = events.filter((event) => event.success && event.assessment?.decision !== "ANOMALOUS");
  return <div className="stack-md"><div className="section-note"><Icon name="info" /><p>Select events only after review. Confirm the selected successful events are normal or benign; failed and anomalous events are rejected. Enrollment must meet the configured maturity minimum.</p></div><Panel title="Baseline profile" subtitle="Select a monitored identity to inspect the persisted enrollment state"><div className="baseline-select-row"><Field label="Monitored identity"><select value={selectedId} onChange={(event) => onSelect(event.target.value)}><option value="">Choose an identity</option>{users.map((user) => <option key={user.id} value={user.external_id}>{user.name} · {user.external_id}</option>)}</select></Field>{baseline && <Pill tone={baseline.status === "mature" ? "green" : "amber"}>{baseline.status.replaceAll("_", " ")}</Pill>}</div><Pagination page={usersPage} pageSize={usersPageSize} total={usersTotal} onPage={onUsersPage} />{!selectedId ? <EmptyState title="Choose a monitored user" detail="Baseline state is stored per monitored identity." /> : baseline ? <><div className="baseline-stats"><StatusLine label="Enrollment events" value={`${baseline.event_count} / ${baseline.minimum_events}`} /><StatusLine label="Current version" value={baseline.version?.toString() ?? "Not enrolled"} /><StatusLine label="Last updated" value={formatDate(baseline.updated_at)} />{baseline.drift_score !== undefined && <StatusLine label="Latest drift score" value={`${baseline.drift_score.toFixed(3)}${baseline.drift_detected ? " · detected" : ""}`} tone={baseline.drift_detected ? "amber" : "green"} />}</div>{baseline.profile && <div className="profile-grid"><ProfileList title="Known devices" values={baseline.profile.device_counts} /><ProfileList title="Known locations" values={baseline.profile.location_counts} /><ProfileList title="Event types" values={baseline.profile.event_type_counts} /></div>}<div className="version-section"><h3>Version history</h3>{versions.length ? versions.map((item) => <div className="version-row" key={item.version}><span className="version-number">v{item.version}</span><div><strong>{item.change_reason}</strong><small>{formatDate(item.created_at)} · {item.source_event_ids.length} source events</small></div></div>) : <p className="muted-text">No enrollment versions recorded.</p>}</div></> : null}</Panel>
    {selectedId && role !== "viewer" && <Panel title="Approve enrollment" subtitle="Review successful event evidence and record a reason"><div className="enrollment-summary"><span>{eligible.length} successful events on this evidence page</span><span>Selected: <strong>{selectedEvents.length}</strong></span></div><div className="evidence-table"><div className="evidence-header"><span>Confirm</span><span>Timestamp / event</span><span>Device / location</span><span>Assessment</span></div>{eligible.map((event) => <label className="evidence-row" key={event.id}><input type="checkbox" checked={selectedEvents.includes(event.id)} onChange={() => onToggle(event.id)} /><span><strong>{event.event_type}</strong><small>{formatDate(event.timestamp)}</small></span><span>{event.device_id ?? "—"}<small>{event.city ?? event.country ?? "Location unavailable"}</small></span><span>{event.assessment ? <Pill tone={event.assessment.decision === "ANOMALOUS" ? "red" : "green"}>{event.assessment.decision}</Pill> : <Pill tone="muted">Unassessed</Pill>}</span></label>)}{!eligible.length && <p className="empty-inline">No successful events on this evidence page.</p>}</div><Pagination page={eventPage} pageSize={eventPageSize} total={eventTotal} onPage={onEventPage} /><p className="form-note">Selection is retained while moving between event history pages. The API records your approval with the baseline version and rejects failed or assessed-anomalous events.</p><form className="enroll-form" onSubmit={onSubmit}><label className="form-note"><input type="checkbox" checked={reviewedAsNormal} onChange={(event) => onReviewedAsNormal(event.target.checked)} /> I reviewed each selected event and confirm it represents normal or benign activity.</label><Field label="Approval reason"><textarea required minLength={8} maxLength={200} value={reason} onChange={(event) => onReason(event.target.value)} placeholder="Describe why these events represent expected behavior." /></Field><button className="button button-primary" disabled={busy || selectedEvents.length === 0 || !reviewedAsNormal}>{busy ? "Saving baseline…" : "Approve selected events"}</button></form></Panel>}
    {selectedId && role === "viewer" && <Panel><div className="section-note"><Icon name="lock" /><p>Baseline enrollment is restricted to Admin and Analyst roles. Your role has read-only access.</p></div></Panel>}</div>;
}

function ModelView({ health, model }: { health: HealthResponse | null; model: ModelResponse | null }) {
  const apiValue = health?.status === "ok" ? "Operational" : health?.database_ready === false ? "Database unavailable" : health?.status === "degraded" ? "Degraded" : "Unavailable";
  const apiTone = health?.status === "ok" ? "green" : health?.status === "degraded" ? "amber" : "red";
  return <div className="stack-md"><div className="metric-grid metric-grid-three"><Metric label="API service" value={apiValue} icon="server" tone={apiTone} detail={health?.service ?? "Health endpoint"} /><Metric label="Inference artifact" value={model?.model_loaded ? "Loaded" : "Unavailable"} icon="cpu" tone={model?.model_loaded ? "green" : "red"} detail={model?.artifact_schema_version ? `Schema ${model.artifact_schema_version}` : "Model status"} /><Metric label="Hybrid threshold" value={model?.fusion?.threshold?.toFixed(2) ?? "—"} icon="chart" detail="Active fusion decision threshold" /></div><div className="overview-grid"><Panel title="Random forest" subtitle="Values from the loaded artifact"><div className="status-list"><StatusLine label="Anomaly threshold" value={model?.random_forest?.threshold?.toFixed(3) ?? "—"} /><StatusLine label="Estimators" value={model?.random_forest?.n_estimators?.toString() ?? "—"} /><StatusLine label="Maximum depth" value={model?.random_forest?.max_depth?.toString() ?? "—"} /></div></Panel><Panel title="Score fusion" subtitle="Configured component weights"><div className="weight-list"><WeightBar label="Random forest" value={model?.fusion?.weights.random_forest ?? 0} /><WeightBar label="Behavioral risk" value={model?.fusion?.weights.behavioral_risk ?? 0} /></div><div className="status-list mt-list"><StatusLine label="Fusion threshold" value={model?.fusion?.threshold?.toFixed(3) ?? "—"} /><StatusLine label="Baseline users bundled in artifact" value={model?.baseline_users?.toString() ?? "—"} /></div></Panel></div><Panel title="Runtime provenance"><div className="status-list"><StatusLine label="Model status" value={model?.status ?? "Unavailable"} /><StatusLine label="Artifact schema" value={model?.artifact_schema_version ?? "—"} /><StatusLine label="Artifact created" value={model?.artifact_created_at ? formatDate(model.artifact_created_at) : "—"} /><StatusLine label="Health timestamp" value={health ? formatDate(health.timestamp) : "—"} /></div></Panel></div>;
}

function AccessView({ account, form, accounts, page, busy, loading, onChange, onSubmit, onPage, onUpdate, onOpenSessions }: {
  account: AnalystAccount; form: { email: string; password: string; role: AnalystAccount["role"] };
  accounts: Page<DirectoryAccount> | null; page: number; busy: boolean; loading: boolean;
  onChange: (value: { email: string; password: string; role: AnalystAccount["role"] }) => void;
  onSubmit: (event: FormEvent) => void; onPage: (page: number) => void;
  onUpdate: (target: DirectoryAccount, input: Partial<Pick<DirectoryAccount, "role" | "status">>) => void;
  onOpenSessions: (target: DirectoryAccount) => void;
}) {
  if (account.role !== "admin") return <UnavailableView title="Administrator access required" detail="Only an Admin can manage analyst accounts and sessions." />;
  return <div className="stack-md">
    <Panel title="Provision analyst account" subtitle="Create an individual account with a least-privilege role">
      <form className="form-stack" onSubmit={onSubmit}>
        <Field label="Work email"><input required type="email" autoComplete="off" value={form.email} onChange={(event) => onChange({ ...form, email: event.target.value })} placeholder="analyst@company.com" /></Field>
        <Field label="Temporary password"><input required type="password" minLength={12} autoComplete="new-password" value={form.password} onChange={(event) => onChange({ ...form, password: event.target.value })} placeholder="At least 12 characters" /></Field>
        <Field label="Role"><select value={form.role} onChange={(event) => onChange({ ...form, role: event.target.value as AnalystAccount["role"] })}><option value="viewer">Viewer · read-only</option><option value="analyst">Analyst · investigate and review</option><option value="admin">Admin · manage workspace</option></select></Field>
        <div className="form-note">The password is sent over the authenticated API and is not displayed after submission. Ask the new user to sign in and keep their credential private.</div>
        <button className="button button-primary" disabled={busy}>{busy ? "Provisioning…" : "Provision account"}</button>
      </form>
    </Panel>
    <Panel title="Analyst accounts" subtitle={`${accounts?.total ?? 0} accounts · role and session controls are administrator only`} flush>
      <div className="table-scroll"><table><thead><tr><th>Account</th><th>Role</th><th>Status</th><th>Sessions</th><th>Last sign-in</th><th>Actions</th></tr></thead>
        <tbody>{accounts?.items.map((item) => <tr key={item.id}>
          <td><span className="cell-primary">{item.email}</span><span className="cell-secondary mono">{item.id}</span></td>
          <td><select aria-label={`Role for ${item.email}`} value={item.role} disabled={busy || item.id === account.id} onChange={(event) => onUpdate(item, { role: event.target.value as AnalystAccount["role"] })}><option value="admin">Admin</option><option value="analyst">Analyst</option><option value="viewer">Viewer</option></select></td>
          <td><select aria-label={`Status for ${item.email}`} value={item.status} disabled={busy || item.id === account.id} onChange={(event) => onUpdate(item, { status: event.target.value as DirectoryAccount["status"] })}><option value="active">Active</option><option value="inactive">Inactive</option></select></td>
          <td>{item.active_sessions}</td><td>{formatDate(item.last_login_at)}</td>
          <td><button className="text-button" onClick={() => onOpenSessions(item)}>View sessions</button></td>
        </tr>)}</tbody></table>
        {loading && !accounts && <p className="muted-text">Loading analyst accounts…</p>}
        {!loading && !accounts?.items.length && <EmptyState title="No analyst accounts found" detail="Provision an account to add a workspace operator." />}
      </div>
      {accounts && <Pagination page={page} pageSize={accounts.page_size} total={accounts.total} onPage={onPage} />}
    </Panel>
  </div>;
}

function AccountSessionsDrawer({ account, sessions, loading, busy, onClose, onRevoke }: {
  account: DirectoryAccount; sessions: AccountSession[]; loading: boolean; busy: boolean; onClose: () => void; onRevoke: () => void;
}) {
  return <Drawer title="Analyst sessions" onClose={onClose}>
    <div className="section-title-row"><div><h3>{account.email}</h3><p className="muted-text">Session records show status and timestamps; bearer credentials are never displayed.</p></div>
      {account.active_sessions > 0 && <button className="button button-danger" disabled={busy} onClick={onRevoke}>Revoke active sessions</button>}</div>
    {loading ? <p className="muted-text">Loading sessions…</p> : sessions.length ? <div className="status-list">{sessions.map((session) => <div className="status-line" key={session.id}><span>{formatDate(session.created_at)}<small className="cell-secondary">Expires {formatDate(session.expires_at)}</small></span><Pill tone={session.status === "active" ? "green" : session.status === "revoked" ? "red" : "muted"}>{session.status}</Pill></div>)}</div> : <EmptyState title="No session records" detail="Sessions appear after this account signs in." />}
  </Drawer>;
}

function AuditView({ account, entries, page, search, loading, onPage, onSearch }: {
  account: AnalystAccount; entries: Page<AuditEntry> | null; page: number; search: string; loading: boolean;
  onPage: (page: number) => void; onSearch: (value: string) => void;
}) {
  if (account.role === "viewer") return <UnavailableView title="Analyst access required" detail="Audit activity is available to Admin and Analyst roles." />;
  const query = search.trim().toLowerCase();
  const visible = (entries?.items ?? []).filter((entry) => `${entry.actor_email ?? ""} ${entry.action} ${entry.resource_type} ${entry.resource_id ?? ""}`.toLowerCase().includes(query));
  return <div className="stack-md"><div className="view-toolbar"><div className="toolbar-copy"><strong>{entries?.total.toLocaleString() ?? "—"} audit entries</strong><span>Search applies to this page of 50 records.</span></div><div className="toolbar-controls"><SearchBox value={search} onChange={onSearch} placeholder="Search actor, action, resource" /></div></div>
    <Panel flush><div className="table-scroll"><table><thead><tr><th>Time</th><th>Actor</th><th>Action</th><th>Resource</th><th>Details</th></tr></thead><tbody>{visible.map((entry) => <tr key={entry.id}><td>{formatDate(entry.created_at)}</td><td>{entry.actor_email ?? "System / removed account"}</td><td><span className="cell-primary">{entry.action}</span></td><td>{entry.resource_type}<span className="cell-secondary mono">{entry.resource_id ?? "—"}</span></td><td><pre className="payload-view">{entry.metadata ? JSON.stringify(entry.metadata, null, 2) : "—"}</pre></td></tr>)}</tbody></table>{loading && !entries && <p className="muted-text">Loading audit entries…</p>}{!loading && !visible.length && <EmptyState title="No audit entries found" detail={query ? "Try another search term." : "Sensitive account, alert, analysis, and baseline actions will appear here."} />}</div>{entries && <Pagination page={page} pageSize={entries.page_size} total={entries.total} onPage={onPage} />}</Panel>
  </div>;
}

function SettingsView({ account, onSignOut }: { account: AnalystAccount; onSignOut: () => void }) {
  return <div className="settings-grid"><Panel title="Signed-in account" subtitle="Identity attached to authenticated API activity"><div className="settings-identity"><div className="avatar avatar-large">{account.email.slice(0, 1).toUpperCase()}</div><div><h3>{account.email}</h3><Pill tone={account.role === "admin" ? "amber" : account.role === "analyst" ? "blue" : "muted"}>{account.role}</Pill></div></div><div className="status-list"><StatusLine label="Account ID" value={account.id} mono /><StatusLine label="Role" value={account.role} /><StatusLine label="Session" value="Authenticated" tone="green" /></div><button className="button button-danger" onClick={onSignOut}><Icon name="logout" />Sign out and revoke this session</button></Panel><Panel title="Workspace settings" subtitle="Current backend configuration surfaced by available APIs"><div className="status-list"><StatusLine label="API service" value={healthName()} /><StatusLine label="Model loaded" value="See Model runtime" /><StatusLine label="User preferences" value="Not available from the current API" /></div><div className="section-note"><Icon name="info" /><p>Profile editing, notification preferences, and session duration controls are not exposed by the backend.</p></div></Panel></div>;
}
function healthName() { return "TRUSTRA API"; }

function UserDrawer({ user, history, baseline, versions, role, onClose, onBaseline, onDeactivate, onEvent, onUpdate }: { user: UserRow; history: Page<EventRow> | null; baseline: Baseline | null; versions: BaselineVersion[]; role: AnalystAccount["role"]; onClose: () => void; onBaseline: () => void; onDeactivate: () => void; onEvent: (event: EventRow) => void; onUpdate: (input: { name: string; email: string | null }) => Promise<UserRow> }) {
  const [editing, setEditing] = useState(false);
  const [name, setName] = useState(user.name);
  const [email, setEmail] = useState(user.email ?? "");
  const [saving, setSaving] = useState(false);
  const [editError, setEditError] = useState("");
  async function saveProfile(event: FormEvent) {
    event.preventDefault(); setSaving(true); setEditError("");
    try { await onUpdate({ name: name.trim(), email: email.trim() || null }); setEditing(false); }
    catch (err) { setEditError(messageOf(err)); }
    finally { setSaving(false); }
  }
  return <Drawer title="Monitored user profile" onClose={onClose}><div className="drawer-user-head"><div className="avatar avatar-large">{user.name.slice(0, 1).toUpperCase()}</div><div><h2>{user.name}</h2><span className="mono">{user.external_id}</span></div><Pill tone={user.status === "active" ? "green" : "muted"}>{user.status}</Pill></div><div className="drawer-section"><div className="section-title-row"><h3>Identity details</h3>{role === "admin" && !editing && <button className="text-button" onClick={() => setEditing(true)}>Edit profile</button>}</div>{editing ? <form className="form-stack" onSubmit={saveProfile}><Field label="Display name"><input required maxLength={200} value={name} onChange={(event) => setName(event.target.value)} /></Field><Field label="Email"><input type="email" value={email} onChange={(event) => setEmail(event.target.value)} /></Field>{editError && <p className="danger-text">{editError}</p>}<div className="row-actions"><button type="button" className="button button-subtle" onClick={() => { setEditing(false); setName(user.name); setEmail(user.email ?? ""); }}>Cancel</button><button className="button button-primary" disabled={saving}>{saving ? "Saving…" : "Save profile"}</button></div></form> : <><StatusLine label="Email" value={user.email ?? "Not supplied"} /><StatusLine label="Created" value={formatDate(user.created_at)} /><StatusLine label="Last activity" value={formatDate(user.last_seen_at)} /></>}</div><div className="drawer-section"><div className="section-title-row"><h3>Behavioral baseline</h3><button className="text-button" onClick={onBaseline}>Open baseline view <Icon name="arrow" /></button></div>{baseline ? <><StatusLine label="Maturity" value={baseline.status.replaceAll("_", " ")} tone={baseline.status === "mature" ? "green" : "amber"} /><StatusLine label="Enrollment" value={`${baseline.event_count} / ${baseline.minimum_events} events`} /><StatusLine label="Version" value={baseline.version?.toString() ?? "—"} /><StatusLine label="Saved versions" value={String(versions.length)} /></> : <p className="muted-text">Baseline state is loading or unavailable.</p>}</div><div className="drawer-section"><h3>Recent event history <small>{history?.total ?? 0} total records</small></h3>{history?.items.length ? history.items.slice(0, 8).map((event) => <button className="mini-event" key={event.id} onClick={() => onEvent(event)}><span className="mini-event-dot" /><span><strong>{event.event_type}</strong><small>{formatDate(event.timestamp)}</small></span><Pill tone={event.assessment?.decision === "ANOMALOUS" ? "red" : "muted"}>{event.assessment?.decision ?? "Unassessed"}</Pill></button>) : <p className="muted-text">No events returned for this user.</p>}</div>{role === "admin" && user.status === "active" && <button className="button button-danger" onClick={onDeactivate}>Deactivate monitored user</button>}</Drawer>;
}

function EventDrawer({ event, busy, canAnalyze, onClose, onAnalyze }: { event: EventRow; busy: boolean; canAnalyze: boolean; onClose: () => void; onAnalyze: () => void }) {
  const seq = event.assessment?.sequence_evidence;
  return <Drawer title="Event investigation" onClose={onClose}><div className="event-head"><div><Pill tone={event.assessment?.decision === "ANOMALOUS" ? "red" : event.assessment ? "green" : "muted"}>{event.assessment?.decision ?? "Unassessed"}</Pill><h2>{event.event_type}</h2><span className="mono">{event.id}</span></div>{!event.assessment && canAnalyze && <button className="button button-primary" disabled={busy} onClick={onAnalyze}><Icon name="chart" />{busy ? "Analyzing…" : "Analyze event"}</button>}</div><div className="drawer-section"><h3>Event context</h3><StatusLine label="Monitored user" value={event.user_external_id} mono /><StatusLine label="Timestamp" value={formatDate(event.timestamp)} /><StatusLine label="Ingested" value={formatDate(event.ingested_at)} /><StatusLine label="Source" value={event.source} /><StatusLine label="Outcome" value={event.success ? "Success" : "Failed"} tone={event.success ? "green" : "red"} /><StatusLine label="Device" value={event.device_id ?? "—"} /><StatusLine label="IP address" value={event.ip_address ?? "—"} /><StatusLine label="Location" value={[event.city, event.region, event.country].filter(Boolean).join(", ") || "—"} /></div>{event.assessment ? <><div className="drawer-section"><h3>Assessment explanation</h3><StatusLine label="Hybrid risk score" value={scoreText(event.assessment.score)} /><StatusLine label="Decision level" value={event.assessment.risk_level} /><StatusLine label="Baseline version" value={event.assessment.baseline_version == null ? "Not recorded" : `v${event.assessment.baseline_version}`} /><StatusLine label="Model fingerprint" value={event.assessment.model_fingerprint ?? "Not recorded"} mono /><ul className="reason-list">{event.assessment.reasons.map((reason) => <li key={reason}><Icon name="warning" />{reason}</li>)}</ul></div>{seq && <div className="drawer-section"><h3>Informational sequence evidence</h3><p className="muted-text">Informational only · does not modify risk score or alert decisions.</p><StatusLine label="Sequence engine" value={`${seq.engine_version} (${seq.observation_window_minutes}m window)`} mono /><StatusLine label="Telemetry confidence" value={seq.data_confidence} tone={seq.data_confidence === "high" ? "green" : seq.data_confidence === "medium" ? "amber" : "red"} /><StatusLine label="Missing telemetry" value={seq.missing_telemetry.length ? seq.missing_telemetry.join(", ") : "None"} />{seq.findings.length ? <ul className="reason-list">{seq.findings.map((finding) => <li key={finding.rule_id}><Icon name="info" /><span><strong>{finding.rule_id}</strong> ({finding.severity} · {finding.mitre_detection_strategy} · OCSF {finding.ocsf_class_uid}): {finding.summary}</span></li>)}</ul> : <p className="muted-text">No sequence patterns matched in this window.</p>}</div>}</> : <div className="section-note"><Icon name="info" /><p>{canAnalyze ? "No stored assessment is attached. Run analysis if a usable baseline is available." : "No stored assessment is attached. Event analysis is restricted to Analysts and Admins."}</p></div>}{event.payload && <div className="drawer-section"><h3>Event payload</h3><pre className="payload-view">{JSON.stringify(event.payload, null, 2)}</pre></div>}</Drawer>;
}

function LoginScreen({ email, password, error, busy, onEmail, onPassword, onSubmit }: { email: string; password: string; error: string; busy: boolean; onEmail: (value: string) => void; onPassword: (value: string) => void; onSubmit: (event: FormEvent) => void }) {
  return <main className="login-screen"><section className="login-aside"><div className="login-brand"><div className="brand-symbol"><Icon name="shield" /></div><div><strong>TRUSTRA</strong><small>THREAT INTELLIGENCE</small></div></div><div className="login-message"><span className="eyebrow">SECURITY OPERATIONS PLATFORM</span><h1>Context makes risk actionable.</h1><p>Review behavioral activity, investigate suspicious events, and manage trusted baselines from one analyst workspace.</p><div className="login-rule"><span /><small>IDENTITY · BEHAVIOR · RESPONSE</small></div></div><span className="login-version">TRUSTRA SECURITY CONSOLE</span></section><section className="login-form-side"><form className="login-form" onSubmit={onSubmit}><span className="eyebrow">ANALYST ACCESS</span><h2>Sign in to TRUSTRA</h2><p>Use your provisioned analyst account to continue.</p><Field label="Work email"><input required type="email" autoComplete="username" value={email} onChange={(event) => onEmail(event.target.value)} placeholder="name@company.com" /></Field><Field label="Password"><input required type="password" autoComplete="current-password" value={password} onChange={(event) => onPassword(event.target.value)} placeholder="Enter your password" /></Field>{error && <div className="login-error" role="alert"><Icon name="warning" />{error}</div>}<button className="button button-primary login-submit" disabled={busy}>{busy ? "Verifying…" : "Sign in securely"}<Icon name="arrow" /></button><span className="login-help">Sessions expire automatically after 12 hours.</span></form></section></main>;
}

function Metric({ label, value, detail, icon, tone = "default", onClick }: { label: string; value: string; detail: string; icon: string; tone?: string; onClick?: () => void }) {
  const content = <><div className="metric-top"><span className={`metric-icon ${tone}`}><Icon name={icon} /></span>{onClick && <Icon name="arrow" className="metric-arrow" />}</div><div className="metric-label">{label}</div><div className="metric-value">{value}</div><div className="metric-detail">{detail}</div></>;
  return onClick ? <button className="metric-card metric-interactive" onClick={onClick}>{content}</button> : <div className="metric-card">{content}</div>;
}
function Panel({ title, subtitle, action, flush, children }: { title?: string; subtitle?: string; action?: ReactNode; flush?: boolean; children: ReactNode }) { return <section className={`panel ${flush ? "panel-flush" : ""}`}>{(title || action) && <header className="panel-header"><div>{title && <h2>{title}</h2>}{subtitle && <p>{subtitle}</p>}</div>{action}</header>}<div className={flush ? "panel-body-flush" : "panel-body"}>{children}</div></section>; }
function Field({ label, children }: { label: string; children: ReactNode }) { return <label className="field"><span>{label}</span>{children}</label>; }
function SearchBox({ value, onChange, placeholder }: { value: string; onChange: (value: string) => void; placeholder: string }) { return <label className="search-box"><Icon name="search" /><input value={value} onChange={(event) => onChange(event.target.value)} placeholder={placeholder} /><span>Search</span></label>; }
function Pill({ children, tone = "muted" }: { children: ReactNode; tone?: string }) { return <span className={`pill ${tone}`}>{children}</span>; }
function StatusLine({ label, value, tone, mono }: { label: string; value: string; tone?: string; mono?: boolean }) { return <div className="status-line"><span>{label}</span><strong className={`${tone ?? ""} ${mono ? "mono" : ""}`}>{value}</strong></div>; }
function EmptyState({ title, detail, action }: { title: string; detail: string; action?: ReactNode }) { return <div className="empty-state"><div className="empty-icon"><Icon name="inbox" /></div><strong>{title}</strong><p>{detail}</p>{action}</div>; }
function LoadingState() { return <Panel><div className="empty-state"><div className="loader-mark"><Icon name="shield" /></div><strong>Loading security workspace</strong><p>Connecting to the authenticated TRUSTRA API.</p></div></Panel>; }
function Pagination({ page, pageSize, total, onPage }: { page: number; pageSize: number; total: number; onPage: (page: number) => void }) { const pages = Math.max(1, Math.ceil(total / pageSize)); return <div className="pagination"><span>Showing {total ? (page - 1) * pageSize + 1 : 0}–{Math.min(page * pageSize, total)} of {total.toLocaleString()}</span><div><button disabled={page <= 1} onClick={() => onPage(page - 1)}>Previous</button><span>Page {page} of {pages}</span><button disabled={page >= pages} onClick={() => onPage(page + 1)}>Next</button></div></div>; }
function ProfileList({ title, values }: { title: string; values: unknown }) { const entries = values && typeof values === "object" ? Object.entries(values as Record<string, unknown>) : []; return <div className="profile-list"><h4>{title}</h4>{entries.length ? entries.slice(0, 8).map(([key, value]) => <div key={key}><span>{key}</span><strong>{String(value)}</strong></div>) : <p>No values recorded</p>}</div>; }
function WeightBar({ label, value }: { label: string; value: number }) { return <div className="weight-item"><div><span>{label}</span><strong>{(value * 100).toFixed(0)}%</strong></div><div className="weight-track"><span style={{ width: `${value * 100}%` }} /></div></div>; }
function UnavailableView({ title, detail }: { title: string; detail: string }) { return <Panel><EmptyState title={title} detail={detail} /></Panel>; }
function Modal({ title, onClose, children }: { title: string; onClose: () => void; children: ReactNode }) { return <div className="modal-backdrop" onMouseDown={(event) => { if (event.target === event.currentTarget) onClose(); }}><section className="modal" role="dialog" aria-modal="true" aria-labelledby="modal-title"><header><h2 id="modal-title">{title}</h2><button className="icon-button" onClick={onClose} aria-label="Close"><Icon name="close" /></button></header>{children}</section></div>; }
function Drawer({ title, onClose, children }: { title: string; onClose: () => void; children: ReactNode }) { return <div className="drawer-backdrop" onMouseDown={(event) => { if (event.target === event.currentTarget) onClose(); }}><aside className="drawer" role="dialog" aria-modal="true" aria-label={title}><header className="drawer-header"><div><span className="eyebrow">TRUSTRA / INVESTIGATION</span><h2>{title}</h2></div><button className="icon-button" onClick={onClose} aria-label="Close"><Icon name="close" /></button></header><div className="drawer-body">{children}</div></aside></div>; }
function toneFor(value: string) { const normalized = value.toLowerCase(); if (["critical", "high", "open", "anomalous"].includes(normalized)) return "red"; if (["medium", "acknowledged", "amber"].includes(normalized)) return "amber"; if (["resolved", "low", "normal"].includes(normalized)) return "green"; return "muted"; }
function messageOf(error: unknown) { return error instanceof Error ? error.message : "TRUSTRA could not complete the request."; }

function Icon({ name, className = "" }: { name: string; className?: string }) {
  const props = { viewBox: "0 0 24 24", fill: "none", stroke: "currentColor", strokeWidth: 1.7, strokeLinecap: "round" as const, strokeLinejoin: "round" as const, className, "aria-hidden": true as const };
  const paths: Record<string, ReactNode> = {
    grid: <><rect x="3" y="3" width="7" height="7" rx="1" /><rect x="14" y="3" width="7" height="7" rx="1" /><rect x="3" y="14" width="7" height="7" rx="1" /><rect x="14" y="14" width="7" height="7" rx="1" /></>,
    shield: <><path d="M12 3 20 6v5c0 5-3 8-8 10-5-2-8-5-8-10V6l8-3Z" /><path d="m9 12 2 2 4-4" /></>,
    users: <><circle cx="9" cy="8" r="3" /><path d="M3 20v-1a6 6 0 0 1 12 0v1M16 5a3 3 0 0 1 0 6M18 14a5 5 0 0 1 3 5v1" /></>,
    activity: <><path d="M3 12h4l3-8 4 16 3-8h4" /></>,
    chart: <><path d="M4 19V5M4 19h16" /><path d="m7 15 3-4 3 2 5-7" /></>,
    layers: <><path d="m12 3 9 5-9 5-9-5 9-5Z" /><path d="m3 12 9 5 9-5M3 16l9 5 9-5" /></>,
    cpu: <><rect x="5" y="5" width="14" height="14" rx="2" /><path d="M9 9h6v6H9zM9 1v4M15 1v4M9 19v4M15 19v4M1 9h4M1 15h4M19 9h4M19 15h4" /></>,
    key: <><circle cx="8" cy="15" r="5" /><path d="m11.5 11.5 8-8L22 6l-2 2 2 2-2 2-2-2-3 3" /></>,
    list: <><path d="M8 6h13M8 12h13M8 18h13" /><path d="M3 6h.01M3 12h.01M3 18h.01" /></>,
    settings: <><circle cx="12" cy="12" r="3" /><path d="m19.4 15 1 1.7-1.7 2.9-2-.4a7 7 0 0 1-1.5.9l-.8 1.9h-3.4l-.8-1.9a7 7 0 0 1-1.5-.9l-2 .4L5 16.7 6 15a7 7 0 0 1 0-1.8l-1-1.7 1.7-2.9 2 .4a7 7 0 0 1 1.5-.9l.8-1.9h3.4l.8 1.9a7 7 0 0 1 1.5.9l2-.4 1.7 2.9-1 1.7a7 7 0 0 1 0 1.8Z" /></>,
    logout: <><path d="M10 17l5-5-5-5M15 12H3" /><path d="M12 3h6a2 2 0 0 1 2 2v14a2 2 0 0 1-2 2h-6" /></>,
    plus: <><path d="M12 5v14M5 12h14" /></>,
    arrow: <><path d="M5 12h14M13 6l6 6-6 6" /></>,
    warning: <><path d="M10.3 4.2 2.7 18a2 2 0 0 0 1.8 3h15a2 2 0 0 0 1.8-3L13.7 4.2a2 2 0 0 0-3.4 0Z" /><path d="M12 9v4m0 4h.01" /></>,
    check: <path d="m5 12 4 4L19 6" />,
    close: <path d="m6 6 12 12M18 6 6 18" />,
    search: <><circle cx="10.8" cy="10.8" r="6.8" /><path d="m16 16 5 5" /></>,
    info: <><circle cx="12" cy="12" r="9" /><path d="M12 11v5m0-8h.01" /></>,
    lock: <><rect x="4" y="10" width="16" height="11" rx="2" /><path d="M8 10V7a4 4 0 0 1 8 0v3" /></>,
    inbox: <><path d="M4 4h16l2 11h-6l-2 3h-4l-2-3H2L4 4Z" /><path d="M2 15h6m8 0h6" /></>,
    server: <><rect x="4" y="4" width="16" height="6" rx="1" /><rect x="4" y="14" width="16" height="6" rx="1" /><path d="M8 7h.01M8 17h.01" /></>,
  };
  return <svg {...props} width="18" height="18">{paths[name] ?? paths.info}</svg>;
}
