import messages from "./messages.json";
import {t} from "./Preferences";

// Persisted cases carry the English rule output. Match complete, known message
// templates so the same renderer works for new findings and saved evidence.
const patterns=Object.keys(messages).filter(key=>key.includes("{0}")).map(key=>{
  const parts=key.split(/\{\d+\}/).map(part=>part.replace(/[.*+?^${}()|[\]\\]/g,"\\$&"));
  return {key,pattern:new RegExp("^"+parts.join("(.+?)")+"$")};
});

export function findingText(text:string) {
  if (document.documentElement.lang==="en") return text;
  const exact=t(text);
  if (exact!==text) return exact;
  for (const {key,pattern} of patterns) {
    const match=pattern.exec(text);
    if (match) return t(key).replace(/\{(\d+)\}/g,(_,i:string)=>
      match[Number(i)+1].split(", ").map(t).join(", "));
  }
  const record=/^(Watchlist|Lost\/stolen register) · (.+)\.$/.exec(text);
  if (record) return t(record[1])+" · "+t(record[2]);
  const problems=text.replace(/\.$/,"").toLowerCase().split(", ");
  if (problems.every(problem=>t(problem)!==problem)) return problems.map(t).join(", ");
  return text;
}
