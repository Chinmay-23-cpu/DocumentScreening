import { useSyncExternalStore } from "react";
import messages from "./messages.json";

const catalog: Record<string,string[]> = messages;
type Language = "en" | "hi" | "kn";
type Theme = "light" | "dark";
const languages = {en:"English",hi:"हिन्दी",kn:"ಕನ್ನಡ"};
const subscribers = new Set<()=>void>();

function read(key:string) {
  try { return localStorage.getItem("forgecatch."+key); } catch { return null; }
}
function settings() {
  const lang=read("language");
  return {language:lang==="hi"||lang==="kn"?lang:"en",theme:read("theme")==="light"?"light":"dark"} as const;
}
let current:{language:Language;theme:Theme}=settings();
function apply(next:typeof current) {
  current=next;
  document.documentElement.lang=next.language;
  document.documentElement.dataset.theme=next.theme;
  subscribers.forEach(fn=>fn());

}
apply(current);
window.addEventListener("storage",e=>{
  if (!e.key || e.key.startsWith("forgecatch.")) apply(settings());
});
function change<K extends keyof typeof current>(key:K, value:(typeof current)[K]) {
  try { localStorage.setItem("forgecatch."+key,value); } catch { /* Preferences still apply for this visit. */ }
  apply({...current,[key]:value});
}
function subscribe(fn:()=>void) {
  subscribers.add(fn);
  return ()=>{subscribers.delete(fn);};
}
export function usePreferences() {
  return useSyncExternalStore(subscribe,()=>current);
}
export function t(english:string) {
  if (current.language==="en") return english;
  return catalog[english]?.[current.language==="hi"?0:1]??english;
}
export function Preferences({showLanguage=true}:{showLanguage?:boolean}) {
  const {language,theme}=usePreferences();
  const dark=theme==="dark";
  return <div className="preferences">
    <button type="button" className="theme-switch" aria-pressed={dark} aria-label={t("Dark theme")}
      title={t(dark?"Light theme":"Dark theme")} onClick={()=>change("theme",dark?"light":"dark")}>
      <span aria-hidden="true">{dark?"☾":"☀"}</span>
    </button>
    {showLanguage&&<select aria-label={t("Language")} value={language} onChange={e=>change("language",e.target.value as Language)}>
      {Object.entries(languages).map(([code,name])=><option lang={code} key={code} value={code}>{name}</option>)}
    </select>}
  </div>;
}
