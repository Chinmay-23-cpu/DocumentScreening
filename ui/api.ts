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
export interface Summary {id:string;version:number;created_at:string;status:string}
export interface Case extends Summary {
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
