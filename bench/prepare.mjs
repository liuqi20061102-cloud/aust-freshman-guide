// Optional: prepare an authorized local corpus. Output contains private text, keep outside Git.
import {readFileSync,writeFileSync} from 'node:fs';
import {setArticles,lexicalAll} from '../retrieval.mjs';
import {embeddingText,contentHash} from '../build-embeddings.mjs';
const articles = JSON.parse(readFileSync(process.argv[2])).categories.flatMap(c=>c.articles);
setArticles(articles);
const docs = articles.map((doc,id)=>{
  const text = embeddingText(doc);
  return {id,text,hash:contentHash(text),key:doc.categorySlug+'::'+doc.slug,
    title:doc.title,searchable:doc.retrievable!==false};
});
const questions = readFileSync(new URL('questions.txt',import.meta.url),'utf8')
  .trim().split('\n').filter(l=>l.includes(' ')).map(l=>l.slice(l.indexOf(' ')+1));
const lex = questions.map(q=>lexicalAll(q).map(x=>x.score));
const changed = {...articles[10],summary:'更新示例 '+articles[10].summary};
const text = embeddingText(changed);
writeFileSync(process.argv[3], JSON.stringify({docs,lex,questions,change:{...docs[10],text,hash:contentHash(text)}}),
  {mode:0o600,flag:'wx'});
