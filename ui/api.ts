export type Region = number[] | {x:number;y:number;w?:number;h?:number;width?:number;height?:number};
export interface Finding {
  heatmap?: {region:number[];strength:number}[];
  rule_id:string; version:string; outcome:string; severity:string; source:string; field?:string;
  region?:Region; explanation:string; action:string; group:string; points:number; override?:string; document_ids?:string[];
}
export interface Score {
  total:number; baseline:number; level:string; status:string; coverage:number;
  contributions:Record<string,number>; overrides:string[]; version:string;
}
export interface Field {
  value:string; normalized?:string; confidence:number; region?:Region; source:string;
  review_state:string; reviewer_value?:string;
}
export interface Evidence {
  id:string; type:string; fields:Record<string,Field>; width:number; height:number;
  has_preview:boolean; attempts:{at:string;state:string;detail:string}[]; findings:Finding[]; score:Score; version:number;
}
export interface Summary {checked_at?:string;kind?:string;verdict?:string;auto_decision?:string|null;attempts?:number;findings_count?:number;primary_discard_reason?:string|null;duration_ms?:number;masked_reference?:string;rescan_resolved?:boolean;basis?:string;id:string;version:number;created_at:string;status:string}
export interface Case extends Summary {
  clearance_blocked?:boolean; jobs?:Job[];screenings?:Reading[];notes?:{actor:string;text:string;at:string}[];
  documents:Evidence[];findings:Finding[];score:Score|null;
  decisions:{at:string;actor:string;disposition:string;reason:string;version:number}[];
  events:{at:string;actor:string;action:string;version:number}[];
}
export interface Sample {id:string;title:string;type:string}
export interface User {username:string;role:string}
export class ApiError extends Error { constructor(public status:number,message:string){super(message)} }
export async function api<T>(path:string,method="GET",body?:unknown,signal?:AbortSignal):Promise<T>{
  const multipart=body instanceof FormData;
  const response=await fetch("/api"+path,{method,credentials:"same-origin",signal,
    headers:body!==undefined&&!multipart?{"Content-Type":"application/json"}:undefined,
    body:multipart?body:body!==undefined?JSON.stringify(body):undefined});
  if(!response.ok){
    const info=await response.json().catch(()=>({}));
    throw new ApiError(response.status,typeof info.detail==="string"?info.detail:`Request failed (${response.status}).`);
  }
  return response.status===204?undefined as T:response.json();
}

export type DiscardReason={code:string;category:string;severity:"high"|"medium"|"low";side:string;field?:string|null;region?:number[]|null;sources:string[];message:string;remediation:string}
export type FacePair={combined?:number|null;score_arcface?:number|null;score_adaface?:number|null;status?:string|null;exact?:boolean;abstention_reason?:string|null;quality_flags?:string[];aligned_size?:number}
export type Job={outcomes?:Record<string,string>;checks?:Check[];id:string;case_id:string;state:string;stage:number;kind:string;at:string}
export type Check={id:string;stage:number;status:string;source:string;required:boolean;action:string;side:string;explanation:string;measurement:Record<string,unknown>;region?:number[];confidence?:number;expected?:string|number}
export type Reading={id:string;kind:string;actor:string;version:number;at:string;assessment:{local_reference?:boolean;duration_ms?:number;rejected?:boolean;evidence_strength?:string;altered_count?:number;comparison?:Comparison[];discard_reasons?:DiscardReason[];auto_decision?:"VALID"|"TAMPERED"|"REUPLOAD"|"INCONCLUSIVE";auto_decision_reason?:string|null;verdict:string;explanation:string;coverage:string;masked_reference?:string;stages:{stage:number;title:string;status:string}[];checks:Check[]}}
export type Layer={side:string;id:string;src:string;label:string;width?:number;height?:number}

export type Comparison = {reference?:string;note?:string;key:string;label:string;outcome:string;printed:boolean;decoded:boolean;basis:string;side?:string;region?:number[];confidence?:number;similarity?:number}
export type ReviewValues = Record<string,{ocr:string|null;qr:string|null;reference?:string|null;reference_qr?:string|null;ocr_source?:string|null}>
